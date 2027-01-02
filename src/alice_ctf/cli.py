from __future__ import annotations

import json
import os
import re
import shlex
import shutil
import sqlite3
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from datetime import UTC, datetime
from functools import partial
from pathlib import Path
from typing import Annotated

import typer
from langgraph.checkpoint.sqlite import SqliteSaver
from rich.console import Console
from rich.markdown import Markdown
from rich.table import Table
from rich.text import Text

from .artifacts import load_trace_events, summarize_run_duration, write_success_artifacts
from .clean import clean_alice
from .config import AppConfig, config_path, load_config, normalize_language, save_config
from .executor import DockerExecutor
from .i18n import display_language, phase_name, t
from .llm import StaticLLMClient, create_llm_client
from .loop import AgentLoop
from .logger import RunLogger
from .model_interface import model_names_help, provider_api_key_statuses
from .persistence import EnvironmentMismatchError, RunManifest
from .schema import SAMPLE_CHALLENGE_YAML, Challenge, LLMConfig, load_challenge
from .smoke import SMOKE_FLAG, SMOKE_HEX, write_smoke_challenge


app = typer.Typer(
    no_args_is_help=True,
    help="Single-challenge CTF solving agent.",
)
console = Console()


@app.command("language")
def set_language(
    value: Annotated[
        str | None,
        typer.Argument(help="Language to use: zh/cn/中文 or en/english."),
    ] = None,
) -> None:
    """Show or persist the CLI/agent output language."""
    config = load_config()
    if value is None:
        console.print(t(config.language, "current_language", language=display_language(config.language)))
        console.print(f"{t(config.language, 'config_path')} {config_path()}")
        return

    try:
        language = normalize_language(value)
    except ValueError:
        console.print(f"[red]{t(config.language, 'language_value_error')}[/red]")
        raise typer.Exit(code=1) from None

    path = save_config(AppConfig(language=language))
    console.print(t(language, "language_set", language=display_language(language)))
    console.print(f"{t(language, 'config_path')} {path}")


@app.command()
def doctor(
    strict: Annotated[
        bool,
        typer.Option(
            "--strict/--no-strict",
            help="Exit non-zero when a required check fails.",
        ),
    ] = False,
) -> None:
    """Check local runtime prerequisites."""
    language = load_config().language
    key_statuses = provider_api_key_statuses()
    any_llm_key_ok = any(status["ok"] for status in key_statuses)
    checks = [
        ("Python", sys.version.split()[0], True, True),
    ]
    for status in key_statuses:
        checks.append(
            (
                str(status["env"]),
                t(language, "doctor_set") if status["ok"] else t(language, "doctor_missing"),
                bool(status["ok"]),
                False,
            )
        )
    checks.extend(
        [
        (
            "LLM API key",
            _llm_key_status_from_provider_checks(key_statuses, language),
            any_llm_key_ok,
            True,
        ),
        (
            "docker command",
            shutil.which("docker") or t(language, "doctor_missing"),
            bool(shutil.which("docker")),
            True,
        ),
        ]
    )

    docker_version = t(language, "doctor_not_checked")
    docker_ok = False
    docker_daemon = t(language, "doctor_not_checked")
    docker_daemon_ok = False
    if shutil.which("docker"):
        completed = subprocess.run(
            ["docker", "--version"],
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            check=False,
        )
        docker_version = (completed.stdout or completed.stderr).strip()
        docker_ok = completed.returncode == 0
        info = subprocess.run(
            ["docker", "info", "--format", "{{.ServerVersion}}"],
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            check=False,
        )
        docker_daemon = (info.stdout or info.stderr).strip() or t(language, "doctor_unavailable")
        docker_daemon_ok = info.returncode == 0
    checks.append(("docker --version", docker_version, docker_ok, True))
    checks.append(("docker daemon", docker_daemon, docker_daemon_ok, True))

    for package in ["openai", "pydantic", "yaml", "typer", "rich"]:
        ok = _importable(package)
        checks.append(
            (
                f"python package {package}",
                t(language, "doctor_importable") if ok else t(language, "doctor_missing"),
                ok,
                True,
            )
        )

    table = Table(title=t(language, "doctor_title"))
    table.add_column(t(language, "doctor_check"))
    table.add_column(t(language, "doctor_status"))
    table.add_column(t(language, "doctor_ok"))
    for name, status, ok, _required in checks:
        table.add_row(name, status, t(language, "doctor_yes") if ok else t(language, "doctor_no"))
    console.print(table)

    if strict and not all(ok for _, _, ok, required in checks if required):
        raise typer.Exit(code=1)


@app.command("i")
@app.command()
def init(
    workdir: Annotated[Path, typer.Argument(help="Challenge directory.")] = Path("."),
    force: Annotated[
        bool,
        typer.Option("--force", "-f", help="Overwrite an existing challenge.yml."),
    ] = False,
) -> None:
    """Create a sample challenge.yml."""
    language = load_config().language
    workdir = workdir.resolve()
    workdir.mkdir(parents=True, exist_ok=True)
    target = workdir / "challenge.yml"
    if target.exists() and not force:
        console.print(f"[yellow]{t(language, 'already_exists', path=target)}[/yellow]")
        raise typer.Exit(code=1)
    target.write_text(SAMPLE_CHALLENGE_YAML, encoding="utf-8")
    console.print(f"[green]{t(language, 'wrote')}[/green] {target}")


@app.command("s")
@app.command()
def solve(
    workdir: Annotated[Path, typer.Argument(help="Challenge directory.")] = Path("."),
    schema: Annotated[
        Path | None,
        typer.Option("--schema", help="Path to challenge.yml. Defaults to WORKDIR/challenge.yml."),
    ] = None,
    model: Annotated[
        str | None,
        typer.Option("--model", help=f"Override schema model: {model_names_help()}."),
    ] = None,
    max_steps: Annotated[
        int | None,
        typer.Option("--max-steps", help="Override the step limit (Supervisor rounds in multi-agent mode)."),
    ] = None,
    planning_steps: Annotated[
        int | None,
        typer.Option("--planning-steps", help="Override the single-agent planning step count."),
    ] = None,
    multi_agent: Annotated[
        bool,
        typer.Option("--multi-agent", help="Use a Supervisor, isolated Solvers, and an independent Verifier."),
    ] = False,
    workers: Annotated[
        int | None,
        typer.Option("--workers", min=1, max=4, help="Maximum concurrent Solvers (default: 2); also enables multi-agent mode."),
    ] = None,
    network: Annotated[
        str | None,
        typer.Option(
            "--network",
            help="Docker network for sandbox commands: bridge (default), none (offline), or a custom Docker network name (e.g. an --internal network).",
        ),
    ] = None,
    memory: Annotated[
        str | None,
        typer.Option(
            "--memory",
            help="Override sandbox container memory limit (e.g. 1g, 2g, 4g; max 4g).",
        ),
    ] = None,
    cpus: Annotated[
        str | None,
        typer.Option(
            "--cpus",
            help="Override sandbox container CPU limit (e.g. 2, 4; clamped to host cores).",
        ),
    ] = None,
    new_run: Annotated[
        bool,
        typer.Option("--new", help="Start a fresh run instead of resuming the latest unfinished or solved run."),
    ] = False,
    run: Annotated[
        str | None,
        typer.Option("--run", help="Explicitly resume a specific saved run path, directory name, or run_id."),
    ] = None,
    fake_llm_response: Annotated[
        str | None,
        typer.Option(
            "--fake-llm-response",
            help="Testing hook: use this fixed JSON response instead of DeepSeek.",
            hidden=True,
        ),
    ] = None,
) -> None:
    """Solve one challenge, automatically resuming an unfinished run when safe."""
    language = load_config().language
    workdir = workdir.resolve()
    has_override_flags = any([
        schema is not None,
        model is not None,
        max_steps is not None,
        planning_steps is not None,
        multi_agent,
        workers is not None,
        network is not None,
        memory is not None,
        cpus is not None,
    ])

    if run is not None:
        if new_run or has_override_flags:
            console.print(
                _message(
                    language,
                    en="Cannot combine --run with --new or new-run configuration options (--schema, --model, --max-steps, --planning-steps, --multi-agent, --workers, --network).",
                    zh="不能同时使用 --run 与 --new 或新运行配置参数（--schema、--model、--max-steps、--planning-steps、--multi-agent、--workers、--network）。",
                ),
                style="red",
                markup=False,
                soft_wrap=True,
            )
            raise typer.Exit(code=2)
        _resume_saved_run(
            run=run,
            workdir=workdir,
            fake_llm_response=fake_llm_response,
            language=language,
            explicit=True,
        )
        return

    if not new_run and not has_override_flags:
        decision = _decide_auto_resume(workdir=workdir, language=language)
        if decision.action == "resume" and decision.run_dir is not None:
            _resume_saved_run(
                run=str(decision.run_dir),
                workdir=workdir,
                fake_llm_response=fake_llm_response,
                language=language,
                explicit=False,
            )
            return
        network = decision.network_mode
        if decision.notice:
            console.print(decision.notice, style="cyan", markup=False, soft_wrap=True)

    challenge = load_challenge(workdir, schema.resolve() if schema else None)
    try:
        executor = DockerExecutor.for_category(
            challenge.category,
            network_mode=network if network is not None else "bridge",
            memory=memory,
            cpus=cpus,
        )
    except ValueError as exc:
        console.print(str(exc), style="red", markup=False, soft_wrap=True)
        raise typer.Exit(code=2) from None

    if model:
        challenge.model.name = model
    if max_steps is not None:
        challenge.limits.max_steps = max_steps

    llm = StaticLLMClient(fake_llm_response) if fake_llm_response else create_llm_client(challenge.model)
    loop_kwargs = {}
    if planning_steps is not None:
        loop_kwargs["planning_steps"] = planning_steps
    if schema is not None:
        loop_kwargs["source_schema_path"] = schema.resolve()
    use_team = multi_agent or workers is not None
    if use_team:
        loop_kwargs["workers"] = workers if workers is not None else 2
        if fake_llm_response is not None:
            loop_kwargs["llm_factory"] = lambda *_args, **_kwargs: StaticLLMClient(fake_llm_response)
    loop_class = _create_team_loop if use_team else AgentLoop
    loop = loop_class(
        challenge=challenge,
        challenge_dir=workdir,
        llm=llm,
        executor=executor,
        on_plan=lambda plan: _print_plan(plan, language),
        on_event=lambda event, payload: _print_event(event, payload, language),
        language=language,
        **loop_kwargs,
    )
    _run_and_report(loop, challenge=challenge, challenge_dir=workdir, language=language)


@dataclass(frozen=True)
class _SavedRunStatus:
    finished: bool
    solved: bool
    blocked: bool


@dataclass(frozen=True)
class _AutoResumeDecision:
    action: str  # "resume" or "new"
    run_dir: Path | None = None
    notice: str | None = None
    network_mode: str | None = None


def _has_running_tool_execution(run_dir: Path) -> bool:
    db_paths = [run_dir / "executions.sqlite", *run_dir.glob("agents/*/run/executions.sqlite")]
    for db_path in db_paths:
        if not db_path.is_file() or db_path.stat().st_size == 0:
            continue
        try:
            connection = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True, timeout=2)
            try:
                row = connection.execute(
                    "SELECT 1 FROM tool_executions WHERE status = 'running' LIMIT 1"
                ).fetchone()
                if row is not None:
                    return True
            finally:
                connection.close()
        except sqlite3.Error:
            continue
    return False


def _inspect_saved_run(run_dir: Path) -> _SavedRunStatus:
    state_json: dict | None = None
    state_path = run_dir / "state.json"
    if state_path.is_file():
        try:
            loaded = json.loads(state_path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                state_json = loaded
        except (OSError, json.JSONDecodeError):
            state_json = None

    blocked = (
        (state_json is not None and state_json.get("status") == "recovery_blocked")
        or _has_running_tool_execution(run_dir)
    )

    run_state: dict | None = None
    checkpoint_path = run_dir / "checkpoints.sqlite"
    if checkpoint_path.is_file() and checkpoint_path.stat().st_size > 0:
        try:
            with SqliteSaver.from_conn_string(str(checkpoint_path)) as saver:
                saved = saver.get_tuple({"configurable": {"thread_id": run_dir.name}})
                if saved is not None:
                    candidate = saved.checkpoint.get("channel_values", {}).get("run")
                    if isinstance(candidate, dict):
                        run_state = candidate
        except Exception:
            run_state = None

    source = run_state if run_state is not None else state_json
    if source is None:
        return _SavedRunStatus(finished=False, solved=False, blocked=blocked)

    finished = source.get("next_node") == "end" or source.get("phase") == "finished"
    solved = finished and bool(source.get("flag"))
    return _SavedRunStatus(finished=finished, solved=solved, blocked=blocked)


def _saved_executor(manifest: RunManifest, challenge: Challenge) -> DockerExecutor:
    config = getattr(manifest, "executor_identity", {}).get("configuration", {})
    if not isinstance(config, dict):
        raise ValueError("Invalid saved sandbox configuration")
    # A legacy manifest without a network setting cannot authorize networking.
    network = config.get("network", "none")
    if not isinstance(network, str):
        raise ValueError("Invalid saved sandbox network configuration")
    memory = config.get("memory")
    if memory is not None and not isinstance(memory, str):
        raise ValueError("Invalid saved sandbox memory configuration")
    cpus = config.get("cpus")
    if cpus is not None and not isinstance(cpus, str):
        raise ValueError("Invalid saved sandbox CPU configuration")
    persistent = config.get("persistent", True)
    if not isinstance(persistent, bool):
        raise ValueError("Invalid saved sandbox persistence configuration")
    if "profile" in config:
        if not isinstance(config["profile"], str):
            raise ValueError("Invalid saved sandbox profile")
        return DockerExecutor(
            profile=config["profile"],
            network_mode=network,
            memory=memory,
            cpus=cpus,
            persistent=persistent,
        )
    return DockerExecutor.for_category(
        challenge.category,
        network_mode=network,
        memory=memory,
        cpus=cpus,
        persistent=persistent,
    )


def _decide_auto_resume(*, workdir: Path, language) -> _AutoResumeDecision:
    latest_dir = _latest_run_dir_or_none(workdir)
    if latest_dir is None:
        return _AutoResumeDecision(action="new")
    try:
        manifest = RunManifest.load(latest_dir)
        challenge = Challenge.model_validate(manifest.challenge)
        executor = _saved_executor(manifest, challenge)
    except (OSError, ValueError, EnvironmentMismatchError) as exc:
        console.print(_message(
            language,
            en=f"Cannot restore saved sandbox settings ({exc}). Use --new with an explicit --network to start fresh.",
            zh=f"无法恢复保存的沙箱设置（{exc}）。如需重新开始，请使用 --new 并用 --network 指定网络。",
        ), style="red", markup=False, soft_wrap=True)
        raise typer.Exit(code=1) from None

    if not (latest_dir / "checkpoints.sqlite").is_file():
        return _AutoResumeDecision(action="new", network_mode=executor.network_mode)

    status = _inspect_saved_run(latest_dir)
    if status.blocked:
        return _AutoResumeDecision(action="resume", run_dir=latest_dir)
    if status.solved:
        return _AutoResumeDecision(action="resume", run_dir=latest_dir)
    if status.finished:
        return _AutoResumeDecision(
            action="new",
            network_mode=executor.network_mode,
            notice=_message(
                language,
                en="Previous run finished without a flag; starting a new run with saved memory.",
                zh="上次运行未解出 flag；正在携带已保存的记忆开启新一轮运行。",
            ),
        )

    validate = getattr(manifest, "validate", None)
    if callable(validate):
        try:
            validate(
                executor=executor,
                challenge=challenge,
                challenge_dir=workdir,
                work_dir=Path(getattr(manifest, "work_dir", latest_dir / "work")),
                language=manifest.language,
                planning_steps=manifest.planning_steps,
            )
        except EnvironmentMismatchError as exc:
            return _AutoResumeDecision(
                action="new",
                network_mode=executor.network_mode,
                notice=_message(
                    language,
                    en=f"Previous unfinished run cannot be resumed ({exc}); starting a new run with saved memory.",
                    zh=f"上次未完成的运行因环境变化无法直接续跑（{exc}）；正在携带已保存的记忆开启新一轮运行。",
                ),
            )
    return _AutoResumeDecision(action="resume", run_dir=latest_dir)


def _resume_saved_run(
    *,
    run: str | None,
    workdir: Path,
    fake_llm_response: str | None,
    language,
    explicit: bool,
) -> None:
    resume_context: dict[str, bool] = {}

    def on_event(event, payload):
        if event == "run_resumed":
            resume_context["completed"] = bool(payload.get("completed"))
        _print_event(event, payload, language)

    try:
        run_dir = _resolve_run_dir(run, workdir)
        if not (run_dir / "manifest.json").is_file() or not (run_dir / "checkpoints.sqlite").is_file():
            raise ValueError(_message(
                language,
                en="This run has no recovery manifest/checkpoint. A stage 1 state.json snapshot cannot be resumed.",
                zh="该运行缺少恢复清单或 checkpoint；第 1 阶段的 state.json 快照无法直接恢复。",
            ))
        manifest = RunManifest.load(run_dir)
        language = manifest.language
        challenge = Challenge.model_validate(manifest.challenge)
        challenge_dir = Path(manifest.challenge_dir)
        llm = StaticLLMClient(fake_llm_response) if fake_llm_response else _DeferredLLMClient(challenge.model)
        team_config = getattr(manifest, "team_config", None)
        loop_kwargs = {}
        if team_config is not None:
            loop_kwargs["workers"] = team_config["workers"]
            if fake_llm_response is not None:
                loop_kwargs["llm_factory"] = lambda *_args, **_kwargs: StaticLLMClient(fake_llm_response)
        loop_class = _create_team_loop if team_config is not None else AgentLoop
        loop = loop_class(
            challenge=challenge,
            challenge_dir=challenge_dir,
            llm=llm,
            executor=_saved_executor(manifest, challenge),
            logger=RunLogger(run_dir),
            planning_steps=manifest.planning_steps,
            on_plan=lambda plan: _print_plan(plan, language),
            on_event=on_event,
            language=language,
            resume=True,
            **loop_kwargs,
        )
    except Exception as exc:
        console.print(_message(language, en="Cannot resume:", zh="无法恢复："), str(exc), style="red", markup=False, soft_wrap=True)
        raise typer.Exit(code=1) from None

    hint_suffix = "" if explicit else _message(
        language,
        en=" (use --new to start fresh)",
        zh="（如需重新开始请加 --new）",
    )
    console.print(
        _message(language, en="Resuming run:", zh="恢复运行："),
        f"{run_dir}{hint_suffix}",
        style="cyan",
        markup=False,
        soft_wrap=True,
    )
    _run_and_report(loop, challenge=challenge, challenge_dir=challenge_dir, language=language, resume_context=resume_context)


def _create_team_loop(**kwargs):
    # Keep single-agent startup independent of the optional team runtime.
    from .team_runtime import TeamLoop

    return TeamLoop(**kwargs)


class _DeferredLLMClient:
    """Finished or blocked runs can be inspected without API credentials."""

    def __init__(self, model_config: LLMConfig) -> None:
        self.model_config = model_config
        self.client = None
        self.last_usage: dict[str, int] | None = None
        self.last_reasoning_content: str | None = None

    def complete(self, messages, **kwargs) -> str:
        if self.client is None:
            self.client = create_llm_client(self.model_config)
        text = self.client.complete(messages, **kwargs)
        self.last_usage = getattr(self.client, "last_usage", None)
        self.last_reasoning_content = getattr(self.client, "last_reasoning_content", None)
        return text


def _latest_run_dir_or_none(workdir: Path) -> Path | None:
    runs_dir = workdir / ".alice" / "runs"
    candidates = [path for path in runs_dir.iterdir() if path.is_dir()] if runs_dir.is_dir() else []
    if not candidates:
        return None

    def created_key(path: Path) -> tuple[float, int, str]:
        # Standard names encode creation time. Their mtime changes on resume.
        match = re.fullmatch(r"(\d{8}_\d{6})(?:_(\d+))?", path.name)
        if match:
            try:
                created = datetime.strptime(match[1], "%Y%m%d_%H%M%S").replace(tzinfo=UTC)
                return created.timestamp(), int(match[2] or 1), path.name
            except ValueError:
                pass
        # Programmatic/custom run names have no encoded creation timestamp.
        return path.stat().st_mtime, 0, path.name

    return max(candidates, key=created_key).resolve()


def _latest_run_dir(workdir: Path) -> Path:
    """Choose once, before validation; never silently fall back to an older run."""
    latest = _latest_run_dir_or_none(workdir)
    if latest is None:
        command = "alice s"
        if workdir != Path.cwd().resolve():
            command += " " + shlex.quote(str(workdir))
        raise ValueError(f"No saved runs in {workdir}. Start a new solve with: {command}")
    return latest


def _resolve_run_dir(run: str | None, workdir: Path) -> Path:
    """Omitted references and challenge paths select the latest local run."""
    if run is None:
        return _latest_run_dir(workdir)
    supplied = Path(run).expanduser()
    if supplied.is_dir():
        supplied = supplied.resolve()
        if (supplied / ".alice").is_dir():
            return _latest_run_dir(supplied)
        if (
            any((supplied / name).exists() for name in ("manifest.json", "checkpoints.sqlite", "state.json"))
            or (supplied.parent.name == "runs" and supplied.parent.parent.name == ".alice")
        ):
            return supplied
        return _latest_run_dir(supplied)
    runs_dir = workdir / ".alice" / "runs"
    if supplied.name != run or supplied.is_absolute():
        raise ValueError(f"Run directory does not exist: {run}")
    named = runs_dir / run
    if named.is_dir():
        return named.resolve()
    matches = []
    if runs_dir.is_dir():
        for candidate in sorted(runs_dir.iterdir()):
            if not candidate.is_dir():
                continue
            try:
                manifest = RunManifest.load(candidate)
            except (OSError, ValueError, EnvironmentMismatchError):
                continue
            if manifest.run_id == run:
                matches.append(candidate.resolve())
    if len(matches) == 1:
        return matches[0]
    if len(matches) > 1:
        raise ValueError(f"Multiple runs have run_id {run}; specify an explicit run directory.")
    raise ValueError(f"Run not found: {run} (searched {runs_dir})")


def _print_resume_hint(loop: AgentLoop, language, *, blocked: bool = False) -> None:
    run_dir = loop.logger.run_dir.resolve()
    console.print(_message(language, en="Run directory:", zh="运行目录："), str(run_dir), markup=False, soft_wrap=True)
    challenge_dir = getattr(loop, "challenge_dir", None)
    # Keep the shortcut pinned to this run if another run has since been started.
    use_latest = False
    if challenge_dir is not None and challenge_dir.resolve() == Path.cwd().resolve():
        try:
            use_latest = _latest_run_dir(challenge_dir) == run_dir
        except (OSError, ValueError):
            pass
    if blocked:
        console.print(
            _message(language, en="Start fresh after inspecting:", zh="检查后重新开始："),
            "alice s --new" if use_latest else f"alice s {shlex.quote(str(challenge_dir))} --new" if challenge_dir else "alice s --new",
            markup=False,
            soft_wrap=True,
        )
        return
    console.print(
        _message(language, en="Resume with:", zh="恢复命令："),
        "alice s" if use_latest else f"alice s --run {shlex.quote(str(run_dir))}",
        markup=False,
        soft_wrap=True,
    )


def _run_and_report(
    loop: AgentLoop, *, challenge: Challenge, challenge_dir: Path, language,
    resume_context: dict[str, bool] | None = None,
) -> None:
    try:
        result = loop.run()
    except KeyboardInterrupt:
        console.print(_message(language, en="Run interrupted.", zh="运行已中断。"), style="yellow")
        _print_resume_hint(loop, language)
        raise typer.Exit(code=130) from None
    except Exception as exc:
        console.print(_message(language, en="Run failed:", zh="运行失败："), str(exc), style="red", markup=False)
        _print_resume_hint(loop, language)
        raise typer.Exit(code=1) from None

    if result.flag:
        elapsed = summarize_run_duration(load_trace_events(result.run_dir), language)
        console.print(f"[green]{t(language, 'solved')}[/green] {result.flag}")
        console.print(f"[green]{_message(language, en='Elapsed:', zh='总用时：')}[/green] {elapsed}")
        _print_token_usage(loop, language)
        if resume_context and resume_context.get("completed"):
            console.print(_message(
                language,
                en="This run was already complete; saved results were reused. Use 'alice s --new' or 'alice c --runs' to start over.",
                zh="该运行已完成，已复用保存的结果。如需重新解题，请使用 alice s --new 或先运行 alice c --runs。",
            ))
            return
        try:
            artifacts = write_success_artifacts(
                challenge_dir=challenge_dir,
                run_dir=result.run_dir,
                challenge=challenge,
                flag=result.flag,
                language=language,
            )
        except Exception as exc:
            console.print(
                f"[yellow]{_message(language, en='Solved, but artifact generation failed:', zh='已解出，但整理 writeup/脚本失败：')}[/yellow] {exc}"
            )
        else:
            console.print(f"[green]{t(language, 'wrote')}[/green] {_display_path(artifacts.writeup_path)}")
            console.print(f"[green]{t(language, 'wrote')}[/green] {_display_path(artifacts.solve_path)}")
    else:
        console.print(f"[yellow]{t(language, 'finished_status')}[/yellow] {result.status}")
        if result.reason:
            console.print(result.reason)
        _print_token_usage(loop, language)

    if result.status == "recovery_blocked":
        console.print(_message(
            language,
            en="Recovery stopped. Check the saved run and environment before retrying; uncertain tool effects are not replayed automatically.",
            zh="恢复已停止。请先检查保存的运行和环境；结果未知的工具操作不会自动重放。",
        ), style="yellow")
        _print_resume_hint(loop, language, blocked=True)
    elif result.status in {"interrupted", "error"}:
        _print_resume_hint(loop, language)

    if result.status not in {"success", "done"}:
        raise typer.Exit(code=1)


def _print_token_usage(loop: AgentLoop, language) -> None:
    usage = getattr(getattr(loop, "state", None), "token_usage", None)
    if not isinstance(usage, dict) or not usage.get("calls"):
        return
    prompt_tokens = int(usage.get("prompt_tokens", 0) or 0)
    completion_tokens = int(usage.get("completion_tokens", 0) or 0)
    cache_hit = int(usage.get("cache_hit_tokens", 0) or 0)
    reasoning = int(usage.get("reasoning_tokens", 0) or 0)
    hit_pct = (cache_hit / prompt_tokens * 100.0) if prompt_tokens > 0 else 0.0
    extra = f", reasoning {reasoning:,}" if reasoning > 0 else ""
    label = _message(language, en="Tokens:", zh="Token 消耗：")
    summary = (
        f"{prompt_tokens:,} in ({hit_pct:.1f}% cached) / "
        f"{completion_tokens:,} out{extra} ({int(usage['calls'])} calls)"
    )
    console.print(f"[cyan]{label}[/cyan] {summary}")


@app.command("c")
@app.command()
def clean(
    workdir: Annotated[Path, typer.Argument(help="Challenge directory.")] = Path("."),
    runs: Annotated[
        bool,
        typer.Option("--runs", help="Remove WORKDIR/.alice run artifacts."),
    ] = False,
    image: Annotated[
        bool,
        typer.Option("--image", help="Remove the alice Docker image."),
    ] = False,
    docker_cache: Annotated[
        bool,
        typer.Option("--docker-cache", help="Prune Docker build cache."),
    ] = False,
    all_targets: Annotated[
        bool,
        typer.Option(
            "--all",
            help=(
                "Clean runs, Docker image, and Docker build cache. "
                "This is the default when no target option is passed."
            ),
        ),
    ] = False,
) -> None:
    """Clean alice run artifacts and optional Docker resources."""
    language = load_config().language
    result = clean_alice(
        workdir=workdir,
        runs=runs,
        image=image,
        docker_cache=docker_cache,
        all_targets=all_targets,
    )
    for message in result.messages:
        console.print(f"[green]{_message(language, en='clean:', zh='清理：')}[/green] {message}")
    for error in result.errors:
        console.print(f"[red]{_message(language, en='clean error:', zh='清理错误：')}[/red] {error}")
    if result.errors:
        raise typer.Exit(code=1)


@app.command()
def smoke(
    real_llm: Annotated[
        bool,
        typer.Option(
            "--real-llm/--fake-llm",
        help="Use the configured real LLM for the smoke test. The fake LLM path is free.",
        ),
    ] = False,
    max_steps: Annotated[
        int,
        typer.Option("--max-steps", help="Maximum agent steps for the smoke test."),
    ] = 5,
) -> None:
    """Run a tiny local challenge through the Docker agent loop."""
    language = load_config().language
    smoke_dir = Path(tempfile.mkdtemp(prefix="alice-smoke."))
    write_smoke_challenge(smoke_dir)
    challenge = load_challenge(smoke_dir)
    challenge.limits.max_steps = max_steps

    if real_llm:
        llm = create_llm_client(challenge.model)
    else:
        command = (
            "python3 -c \"import codecs; "
            f"print(codecs.decode('{SMOKE_HEX}', 'hex').decode())\""
        )
        llm = StaticLLMClient(
            json.dumps(
                {
                    "action": "run_command",
                    "command": command,
                    "rationale": "解码 smoke 测试 flag。" if language == "zh" else "Decode the smoke-test flag.",
                }
            )
        )

    result = AgentLoop(
        challenge=challenge,
        challenge_dir=smoke_dir,
        llm=llm,
        executor=DockerExecutor(),
        language=language,
    ).run()

    if result.flag == SMOKE_FLAG:
        console.print(f"[green]{t(language, 'smoke_solved')}[/green] {result.flag}")
        return

    console.print(f"[red]{t(language, 'smoke_failed')}[/red] status={result.status}")
    if result.reason:
        console.print(result.reason)
    raise typer.Exit(code=1)


def _importable(package: str) -> bool:
    try:
        __import__(package)
        return True
    except Exception:
        return False


def _llm_key_status(deepseek_key_ok: bool, openai_key_ok: bool, language) -> str:
    if deepseek_key_ok and openai_key_ok:
        return t(language, "llm_key_both")
    if deepseek_key_ok:
        return t(language, "llm_key_deepseek")
    if openai_key_ok:
        return t(language, "llm_key_openai")
    return t(language, "llm_key_missing")


def _llm_key_status_from_provider_checks(statuses: list[dict], language) -> str:
    available = [
        f"{status['provider']} ({status['env']})"
        for status in statuses
        if status.get("ok")
    ]
    if not available:
        return t(language, "llm_key_missing")
    if language == "zh":
        return "可用：" + ", ".join(available)
    return "available: " + ", ".join(available)


def _display_path(path: Path) -> str:
    try:
        return os.path.relpath(path.resolve(), Path.cwd().resolve())
    except Exception:
        return path.name


def _print_plan(plan, language) -> None:
    console.rule(f"[bold cyan]{t(language, 'plan_rule')}")
    console.print(Markdown(plan.to_markdown(language)))
    console.rule(f"[bold cyan]{t(language, 'solving_rule')}")


def _print_event(event: str, payload: dict, language) -> None:
    # Keep the label and message in one Rich print so worker threads cannot
    # interleave a task label with another child's output.
    emit = console.print
    role, task_id = payload.get("role"), payload.get("task_id")
    if role in {"solver", "verifier"} and task_id:
        emit = partial(console.print, Text(f"[{role}:{task_id}]", style="dim"))
    if event == "team_started":
        emit(
            _message(language, en="Agent team started; maximum concurrent Solvers:", zh="多 Agent 已启动；Solver 并发上限："),
            payload.get("workers", 2), style="cyan", markup=False,
        )
        return
    if event == "team_dispatch":
        emit(
            _message(language, en="Supervisor dispatched subtasks.", zh="Supervisor 已分配子任务。"),
            style="cyan", markup=False,
        )
        return
    if event == "team_worker_done":
        emit(
            _message(language, en="Solver finished:", zh="Solver 已结束："),
            payload.get("task_id", "solver"), payload.get("status", "done"),
            style="blue", markup=False,
        )
        return
    if event == "team_verified":
        emit(
            _message(language, en="Verifier result:", zh="Verifier 检查结果："),
            payload.get("task_id", ""), payload.get("verdict", payload.get("status", "uncertain")),
            style="cyan", markup=False,
        )
        return
    if event == "run_resumed":
        phase = phase_name(language, payload.get("phase", "solve"))
        next_nodes = ", ".join(payload.get("next_nodes", [])) or _message(language, en="finished", zh="已完成")
        emit(
            _message(language, en="Checkpoint:", zh="恢复位置："),
            f"{phase}, step={payload.get('step', 0)}, next={next_nodes}",
            style="cyan", markup=False,
        )
        return
    if event == "run_started":
        key = "planning_started" if payload.get("phase") == "planning" else "run_started"
        emit(f"[cyan]{t(language, key)}[/cyan]")
        return
    if event == "llm_wait":
        phase = phase_name(language, payload["phase"])
        emit("[dim]" + t(language, "llm_wait", phase=phase) + "[/dim]")
        return
    if event == "command_start":
        phase = phase_name(language, payload["phase"])
        summary = _command_summary(payload.get("command", ""), payload.get("rationale", ""), language)
        emit(
            f"[blue]{t(language, 'command_start_brief', phase=phase, summary=summary)}[/blue]"
        )
        return
    if event == "tool_start":
        phase = phase_name(language, payload["phase"])
        summary = payload.get("rationale") or payload["tool"]
        emit(f"[blue]{phase}: {summary}[/blue]", highlight=False)
        return
    if event == "tool_batch_start":
        phase = phase_name(language, payload["phase"])
        tools = ", ".join(payload.get("tools", []))
        rationale = payload.get("rationale") or ""
        summary = f"{rationale} ({tools})" if rationale else tools
        emit(f"[blue]{phase}: {summary}[/blue]", highlight=False)
        return
    if event == "tool_done":
        if payload["status"] != "success":
            phase = phase_name(language, payload["phase"])
            emit("[dim]" + t(language, "command_done_failed", phase=phase) + "[/dim]")
        return
    if event == "command_done":
        candidates = payload.get("candidate_count", 0)
        phase = phase_name(language, payload["phase"])
        if candidates:
            emit(
                "[dim]"
                + t(language, "command_done_candidates", phase=phase, count=candidates)
                + "[/dim]"
            )
        elif payload["timed_out"]:
            emit("[dim]" + t(language, "command_done_timeout", phase=phase) + "[/dim]")
        elif payload["exit_code"] != 0:
            emit("[dim]" + t(language, "command_done_failed", phase=phase) + "[/dim]")
        return
    if event == "command_skipped":
        emit(
            "[dim]"
            + t(language, "command_skipped", phase=phase_name(language, payload["phase"]))
            + "[/dim]"
        )
        return
    if event == "plan_ready":
        emit(f"[cyan]{t(language, 'planning_complete')}[/cyan]")
        return
    if event == "flag_submitted":
        emit(
            "[cyan]"
            + t(
                language,
                "flag_submitted",
                phase=phase_name(language, payload["phase"]),
            )
            + "[/cyan]"
        )


def _command_summary(command: str, rationale: str, language) -> str:
    if rationale.strip() and not _looks_command_like(rationale):
        return _brief_text(rationale)

    lowered = command.lower()
    if ("cat >" in lowered or "tee " in lowered) and any(
        token in lowered for token in ("python", "sage", "bash", "sh ")
    ):
        return t(language, "summary_write_and_run_script")
    if any(token in lowered for token in ("nc ", "ncat ", "curl ", "wget ", "socket", "requests", "http://", "https://")):
        return t(language, "summary_connect_remote")
    if any(token in lowered for token in ("factordb", "search_query", "google", "bing")):
        return t(language, "summary_check_external")
    if any(token in lowered for token in ("python", "sage", "solve.py", "exploit.py")):
        return t(language, "summary_run_script")
    if any(token in lowered for token in ("openssl", "hashcat", "john", "base64", "xxd", "sha", "aes", "rsa")):
        return t(language, "summary_decode_or_crypto")
    if any(token in lowered for token in ("gdb", "checksec", "readelf", "objdump", "rabin2", "ghidra", "angr")):
        return t(language, "summary_analyze_binary")
    if re.search(r"\b(ls|find|file|cat|sed|head|tail|strings|tree)\b", lowered):
        return t(language, "summary_inspect_files")
    return t(language, "summary_generic_command")


def _brief_text(text: str, max_chars: int = 90) -> str:
    collapsed = " ".join(text.strip().split())
    if len(collapsed) <= max_chars:
        return collapsed
    return collapsed[: max_chars - 1].rstrip() + "..."


def _looks_command_like(text: str) -> bool:
    lowered = text.lower()
    if "\n" in text or "```" in text or "/work/" in lowered or "<<" in text:
        return True
    return bool(
        re.search(
            r"(^|\s|\$)(cat|python3?|sage|bash|sh|nc|ncat|curl|wget|gdb|checksec|readelf|objdump|strings|file|sed)\b",
            lowered,
        )
    )


def _message(language, *, en: str, zh: str) -> str:
    return zh if language == "zh" else en
