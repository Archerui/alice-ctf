"""Tests for P0-P2 token, prefix-cache, compaction, and DeepSeek telemetry optimizations."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

from alice_ctf.artifact_store import ArtifactStore
from alice_ctf.context import ContextBuilder
from alice_ctf.executor import CommandResult
from alice_ctf.graph_runtime import (
    COMPACTION_KEEP_RECENT_TURNS,
    COMPACTION_MAX_TURNS,
)
from alice_ctf.knowledge import KnowledgeStore
from alice_ctf.knowledge_tools import register_knowledge_tools
from alice_ctf.loop import AgentLoop
from alice_ctf.memory import MemoryManager
from alice_ctf.model_interface import (
    ChatCall,
    build_responses_kwargs,
    call_chat_model_detailed,
    extract_chat_completion_text,
    extract_response_usage,
)
from alice_ctf.prompt import (
    MAX_VALIDATOR_OBSERVATION_CHARS,
    build_candidate_validation_messages,
    compact_skill_catalog,
    compact_tool_specs,
    parse_sections,
    prune_observation,
)
from alice_ctf.schema import Category, Challenge, Limits, Remote
from alice_ctf.team_prompt import build_supervisor_messages
from alice_ctf.team_protocol import Subtask, WorkerResult
from alice_ctf.tool_protocol import ToolCall, ToolResult
from alice_ctf.tools import ToolRegistry


class FakeExecutor:
    def __init__(self, stdout: str = "ok\n") -> None:
        self.stdout = stdout
        self.calls: list[str] = []

    def run(self, command: str, *_args, **_kwargs) -> CommandResult:
        self.calls.append(command)
        return CommandResult(command, 0, self.stdout, "", 0.01)


class UsageAndReasoningLLM:
    def __init__(self, responses: list[str | BaseException], *, reasoning: str | None = None) -> None:
        self.responses = list(responses)
        self.reasoning = reasoning
        self.messages: list[list[dict]] = []
        self.last_usage: dict[str, int] | None = None
        self.last_reasoning_content: str | None = None

    def complete(self, messages, **_kwargs) -> str:
        # Deep-copy messages as sent at call time so later mutations cannot hide prefix bugs.
        self.messages.append([dict(m) for m in messages])
        item = self.responses.pop(0)
        if isinstance(item, BaseException):
            raise item
        prompt_tokens = sum(len(str(m.get("content", ""))) for m in messages) // 4
        cache_hit = int(prompt_tokens * 0.85) if len(self.messages) > 1 else 0
        self.last_usage = {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": max(1, len(item) // 4),
            "total_tokens": prompt_tokens + max(1, len(item) // 4),
            "cache_hit_tokens": cache_hit,
            "cache_miss_tokens": prompt_tokens - cache_hit,
            "reasoning_tokens": 50 if self.reasoning else 0,
        }
        self.last_reasoning_content = self.reasoning
        return item


def test_extract_response_usage_supports_deepseek_and_openai_formats() -> None:
    ds_resp = SimpleNamespace(
        usage=SimpleNamespace(
            prompt_tokens=1000,
            completion_tokens=120,
            total_tokens=1120,
            prompt_cache_hit_tokens=850,
            prompt_cache_miss_tokens=150,
            completion_tokens_details=SimpleNamespace(reasoning_tokens=80),
        )
    )
    assert extract_response_usage(ds_resp) == {
        "prompt_tokens": 1000,
        "completion_tokens": 120,
        "total_tokens": 1120,
        "cache_hit_tokens": 850,
        "cache_miss_tokens": 150,
        "reasoning_tokens": 80,
    }

    oai_resp = SimpleNamespace(
        usage=SimpleNamespace(
            input_tokens=600,
            output_tokens=90,
            input_tokens_details=SimpleNamespace(cached_tokens=400),
            output_tokens_details=SimpleNamespace(reasoning_tokens=30),
        )
    )
    assert extract_response_usage(oai_resp) == {
        "prompt_tokens": 600,
        "completion_tokens": 90,
        "total_tokens": 690,
        "cache_hit_tokens": 400,
        "cache_miss_tokens": 200,
        "reasoning_tokens": 30,
    }


def test_native_tool_calls_extract_and_responses_strips_reasoning_content() -> None:
    tc_resp = SimpleNamespace(
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(
                    content=None,
                    reasoning_content="Let me read chall.py first.",
                    tool_calls=[
                        SimpleNamespace(
                            function=SimpleNamespace(
                                name="read_file",
                                arguments='{"path":"chall.py"}',
                            )
                        )
                    ],
                )
            )
        ],
        usage=SimpleNamespace(prompt_tokens=100, completion_tokens=20, prompt_cache_hit_tokens=64),
    )
    parsed = json.loads(extract_chat_completion_text(tc_resp))
    assert parsed == {
        "action": "call_tool",
        "tool": "read_file",
        "arguments": {"path": "chall.py"},
        "rationale": "",
    }

    client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=lambda **_kw: tc_resp)))
    detailed = call_chat_model_detailed(
        client,
        ChatCall(provider="deepseek", model="deepseek-flash", messages=[{"role": "user", "content": "hi"}], temperature=0.1),
    )
    assert detailed.reasoning_content == "Let me read chall.py first."
    assert detailed.usage["cache_hit_tokens"] == 64

    resp_kwargs = build_responses_kwargs(
        ChatCall(
            provider="gpt",
            model="gpt-6.1-sol",
            messages=[
                {"role": "assistant", "content": "{}", "reasoning_content": "secret thought"},
            ],
            temperature=None,
            reasoning_effort="high",
        )
    )
    assert "reasoning_content" not in resp_kwargs["input"][0]


def test_compact_tool_specs_and_category_skill_catalog_reduce_prompt_size(tmp_path: Path) -> None:
    reg = ToolRegistry(FakeExecutor(), tmp_path, ArtifactStore(tmp_path), Remote())
    ks = KnowledgeStore(tmp_path / "k.sqlite")
    register_knowledge_tools(reg, ks, lambda: None, lambda: 0)
    raw_specs = [s.model_dump(mode="json") for s in reg.specs()]
    slim_specs = compact_tool_specs(raw_specs)

    raw_size = len(json.dumps(raw_specs, separators=(",", ":")))
    slim_size = len(json.dumps(slim_specs, separators=(",", ":")))
    assert slim_size < raw_size * 0.45
    assert all("output_schema" not in item for item in slim_specs)
    assert all("$defs" not in json.dumps(item) for item in slim_specs)

    raw_cat = ks.catalog()
    web_cat = compact_skill_catalog(raw_cat, category=Category.WEB)
    assert len(web_cat) == len(raw_cat)
    crypto_entry = next(item for item in web_cat if item["id"] == "rsa-factorization")
    assert "description" not in crypto_entry
    web_entry = next(item for item in web_cat if item.get("category") == "web")
    assert "description" in web_entry


def test_prune_observation_cleans_noise_and_preserves_artifacts_and_flags() -> None:
    noisy = (
        "\x1b[32mStarting...\x1b[0m\n"
        "Downloading 10%\rDownloading 50%\rDownloading 100%\n"
        + ("same error line\n" * 20)
        + ("A" * 6000) + "\n"
        + ("middle line\n" * 1200)
        + '\nArtifacts (use read_artifact for full output): [{"artifact_id":"art123","kind":"stdout","size_bytes":99999}]'
        + "\nFlag candidates:\n- flag{preserved_tail}"
    )
    pruned = prune_observation(noisy, max_chars=4000)
    assert "\x1b[" not in pruned
    assert "Downloading 10%" not in pruned and "Downloading 100%" in pruned
    assert "[repeated 19 more times]" in pruned
    assert "chars omitted; use read_artifact" in pruned
    assert "art123" in pruned
    assert "flag{preserved_tail}" in pruned
    assert len(pruned) <= 4100


def test_tool_result_observation_avoids_double_json_escaping_and_sha256_bloat(tmp_path: Path) -> None:
    store = ArtifactStore(tmp_path)
    ref = store.put_text("def f():\n    return \"ok\"\n", source_call_id="c1", kind="file_content")
    res = ToolResult(
        call_id="c1",
        tool_name="read_file",
        status="success",
        output={"path": "chall.py", "content": 'def f():\n    return "ok"\n', "start_line": 1, "end_line": 2, "total_lines": 2},
        artifacts=[ref],
    )
    obs = res.observation()
    assert 'def f():\n    return "ok"' in obs
    assert ref.artifact_id in obs
    assert ref.sha256 not in obs


def test_context_builder_keeps_stable_append_order_without_explicit_query() -> None:
    memory = MemoryManager(challenge_id="c", run_id="r", environment_id="e")
    m1 = memory.record(call_id="c1", kind="fact", text="alpha modulus", step=1)
    m2 = memory.record(call_id="c2", kind="fact", text="beta exponent", step=2)
    m3 = memory.record(call_id="c3", kind="fact", text="gamma padding", step=3)
    challenge = Challenge(name="rsa", category=Category.CRYPTO)

    ctx1 = ContextBuilder().build(challenge=challenge, memory=memory, last_observation="gamma gamma gamma")
    ctx2 = ContextBuilder().build(challenge=challenge, memory=memory, last_observation="alpha beta")

    assert [item["id"] for item in ctx1["key_facts"]] == [m1.id, m2.id, m3.id]
    assert [item["id"] for item in ctx2["key_facts"]] == [m1.id, m2.id, m3.id]


def test_candidate_validator_caps_observation_and_focuses_around_candidate() -> None:
    long_obs = ("X" * 15000) + "\nRESULT: flag{needle_in_haystack}\n" + ("Y" * 15000)
    candidate = {"value": "flag{needle_in_haystack}", "source": "stdout", "confidence": 80, "status": "candidate"}
    msgs = build_candidate_validation_messages(
        challenge=Challenge(name="c", category=Category.CRYPTO),
        candidate=candidate,
        candidates=[candidate],
        history=[{"action": "run_command", "command": f"cmd {i}", "observation_excerpt": "z" * 2000} for i in range(10)],
        last_observation=long_obs,
        language="en",
    )
    sections = parse_sections(msgs[1]["content"])
    assert "flag{needle_in_haystack}" in sections["last_observation"]
    assert len(sections["last_observation"]) <= MAX_VALIDATOR_OBSERVATION_CHARS + 64
    assert len(json.loads(sections["recent_history"])) == 4


def test_supervisor_compacts_superseded_worker_results() -> None:
    tasks = [
        Subtask(id="old", goal="Old attempt"),
        Subtask(id="retry", goal="New attempt", supersedes="old"),
    ]
    results = [
        WorkerResult(task_id="old", run_id="r1", status="failed", summary="Failed " + ("x" * 1000), failure_reason="boom"),
        WorkerResult(task_id="retry", run_id="r2", status="completed", summary="Worked", candidate_flags=["flag{ok}"]),
    ]
    msgs = build_supervisor_messages(challenge=Challenge(name="c"), tasks=tasks, worker_results=results)
    parsed = json.loads(parse_sections(msgs[1]["content"])["worker_results"])
    old_entry = next(item for item in parsed if item["task_id"] == "old")
    new_entry = next(item for item in parsed if item["task_id"] == "retry")
    assert old_entry["superseded"] is True
    assert "artifacts" not in old_entry
    assert len(old_entry["summary"]) <= 600
    assert new_entry["candidate_flags"] == ["flag{ok}"]


def test_append_only_multiturn_preserves_exact_prefix_reasoning_and_usage(tmp_path: Path) -> None:
    (tmp_path / "chall.py").write_text("n = 77\n", encoding="utf-8")
    llm = UsageAndReasoningLLM(
        [
            json.dumps({"action": "call_tool", "tool": "read_file", "arguments": {"path": "chall.py"}}),
            json.dumps({"action": "call_tool", "tool": "write_file", "arguments": {"path": "solve.py", "content": "print(7*11)\n"}}),
            json.dumps({"action": "run_command", "command": "python3 solve.py"}),
            json.dumps({"action": "finish", "status": "done", "rationale": "Done."}),
        ],
        reasoning="step-by-step chain of thought",
    )
    loop = AgentLoop(
        challenge=Challenge(name="prefix-test", category=Category.CRYPTO, limits=Limits(max_steps=6)),
        challenge_dir=tmp_path,
        llm=llm,
        executor=FakeExecutor(stdout="77\n"),
        planning_steps=0,
    )
    result = loop.run()
    assert result.status == "done"
    assert len(llm.messages) == 4

    # Strict append-only prefix match across every consecutive step (even after creating solve.py!).
    assert len(llm.messages[0]) == 2
    assert len(llm.messages[1]) == 4
    assert len(llm.messages[2]) == 6
    assert len(llm.messages[3]) == 8
    assert llm.messages[1][:2] == llm.messages[0]
    assert llm.messages[2][:4] == llm.messages[1]
    assert llm.messages[3][:6] == llm.messages[2]

    # DeepSeek reasoning_content is preserved on intra-epoch assistant turns.
    assert llm.messages[1][2]["role"] == "assistant"
    assert llm.messages[1][2]["reasoning_content"] == "step-by-step chain of thought"
    # Incremental workspace change is emitted in the volatile user turn without mutating the anchor!
    assert "Added: solve.py" in llm.messages[2][-1]["content"]

    # Usage telemetry recorded in state and trace.jsonl.
    assert loop.state.token_usage["calls"] == 4
    assert loop.state.token_usage["cache_hit_tokens"] > 0
    assert loop.state.token_usage["reasoning_tokens"] == 200
    trace_events = [json.loads(line) for line in loop.logger.trace_path.read_text().splitlines()]
    usage_events = [ev for ev in trace_events if ev["event"] == "llm_usage"]
    assert len(usage_events) == 4
    assert usage_events[-1]["cache_hit_rate"] > 0.8


def test_epoch_compaction_folds_history_and_strips_old_reasoning(tmp_path: Path) -> None:
    # Run COMPACTION_MAX_TURNS + 2 steps to trigger automatic epoch folding.
    responses = [
        json.dumps({"action": "call_tool", "tool": "list_files", "arguments": {}})
        for _ in range(COMPACTION_MAX_TURNS + 1)
    ] + [json.dumps({"action": "finish", "status": "done", "rationale": "Completed after compaction."})]
    llm = UsageAndReasoningLLM(responses, reasoning="verbose thinking")
    loop = AgentLoop(
        challenge=Challenge(name="compact-test", category=Category.MISC, limits=Limits(max_steps=COMPACTION_MAX_TURNS + 5)),
        challenge_dir=tmp_path,
        llm=llm,
        executor=FakeExecutor(),
        planning_steps=0,
    )
    result = loop.run()
    assert result.status == "done"
    assert loop.state.compaction_count == 1
    # Right after compaction, message list shrank to [system, new_anchor] + kept_recent_turns.
    post_compact_msgs = llm.messages[COMPACTION_MAX_TURNS]
    assert len(post_compact_msgs) == 2 + COMPACTION_KEEP_RECENT_TURNS * 2
    assert "<compaction_note>" in post_compact_msgs[1]["content"]
    # Kept turns after compaction have old reasoning_content stripped to save tokens.
    assert all("reasoning_content" not in m for m in post_compact_msgs[2:])
    # Next step after compaction resumes exact prefix caching on the new epoch!
    assert llm.messages[COMPACTION_MAX_TURNS + 1][: len(post_compact_msgs)] == post_compact_msgs


def test_context_overflow_triggers_immediate_compaction_and_retry(tmp_path: Path) -> None:
    llm = UsageAndReasoningLLM([
        json.dumps({"action": "call_tool", "tool": "list_files", "arguments": {}}),
        RuntimeError("Error code: 400 - This model's maximum context length is 131072 tokens"),
        json.dumps({"action": "finish", "status": "done", "rationale": "Recovered from overflow."}),
    ])
    loop = AgentLoop(
        challenge=Challenge(name="overflow-test", category=Category.MISC, limits=Limits(max_steps=5)),
        challenge_dir=tmp_path,
        llm=llm,
        executor=FakeExecutor(),
        planning_steps=0,
    )
    result = loop.run()
    assert result.status == "done"
    assert loop.state.compaction_count == 1
    # Call 0: step 1 (2 msgs); Call 1: step 2 (4 msgs, overflows); Call 2: compacted retry (2 msgs).
    assert len(llm.messages) == 3
    assert len(llm.messages[1]) == 4
    assert len(llm.messages[2]) == 2
    assert "<compaction_note>" in llm.messages[2][1]["content"]
    trace_events = [json.loads(line) for line in loop.logger.trace_path.read_text().splitlines()]
    assert any(ev["event"] == "context_overflow_recovery" for ev in trace_events)


def test_dsml_closed_by_calls_tag_parses_and_long_reasoning_does_not_prematurely_compact(tmp_path: Path) -> None:
    from alice_ctf.actions import parse_action

    malformed_dsml = (
        'Let me write verify.py.\n\n'
        '<｜｜DSML｜｜ invoke name="write_file">\n'
        '<｜｜DSML｜｜ parameter name="path" string="true">verify.py</｜｜DSML｜｜ parameter>\n'
        '<｜｜DSML｜｜ parameter name="content" string="true">print("ok")\n</｜｜DSML｜｜ parameter>\n'
        '</｜｜DSML｜｜ calls>'
    )
    parsed = parse_action(malformed_dsml)
    assert parsed.action == "call_tool"
    assert parsed.tool == "write_file"
    assert parsed.arguments["path"] == "verify.py"

    # Huge reasoning_content (150k chars) must NOT trigger premature compaction on step 2.
    llm = UsageAndReasoningLLM(
        [
            malformed_dsml,
            json.dumps({"action": "finish", "status": "done", "rationale": "Done."}),
        ],
        reasoning="r" * 150_000,
    )
    loop = AgentLoop(
        challenge=Challenge(name="dsml-reasoning", category=Category.MISC, limits=Limits(max_steps=5)),
        challenge_dir=tmp_path,
        llm=llm,
        executor=FakeExecutor(),
        planning_steps=0,
    )
    result = loop.run()
    assert result.status == "done"
    assert loop.state.compaction_count == 0
    # Assistant turn stored in conversation history is clean canonical JSON, not raw DSML!
    assert llm.messages[1][2]["content"].startswith('{"action":"call_tool"')
    assert "DSML" not in llm.messages[1][2]["content"]
