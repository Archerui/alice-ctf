from alice_ctf.context import ContextBuilder
from alice_ctf.memory import MemoryManager
from alice_ctf.schema import Challenge


def test_early_relevant_fact_survives_history_truncation() -> None:
    memory = MemoryManager(challenge_id="c", run_id="r", environment_id="e", known_calls=["read-public"])
    early = memory.record(call_id="early", kind="fact", text="RSA public modulus n=17 and shared prime candidate", evidence=[{"call_id": "read-public"}], step=1)
    for step in range(2, 80):
        memory.record(call_id=f"step-{step}", kind="fact", text=f"Unrelated temporary listing {step}", step=step)
    history = [{"observation_excerpt": f"recent output {step}"} for step in range(20)]
    context = ContextBuilder(max_facts=3).build(challenge=Challenge(name="rsa"), memory=memory, history=history, query="Find RSA modulus prime")
    assert context["key_facts"][0]["id"] == early.id
    assert context["key_facts"][0]["evidence"][0]["call_id"] == "read-public"
    assert len(context["recent_observations"]) == 6
    assert context["memory_count"] == 79
    assert len(memory.items) == 79


def test_rejected_hypothesis_remains_available_after_history_turnover() -> None:
    memory = MemoryManager(challenge_id="c", run_id="r", environment_id="e")
    hypothesis = memory.record(call_id="record", kind="hypothesis", text="RSA moduli share a prime")
    memory.revise(hypothesis.id, call_id="reject", reason="gcd equals one", status="rejected")
    context = ContextBuilder().build(challenge=Challenge(name="rsa"), memory=memory, history=[{"step": i} for i in range(40)])
    assert not context["hypotheses"]
    assert context["failed_attempts"][0]["id"] == hypothesis.id
    assert context["failed_attempts"][0]["revisions"][0]["reason"] == "gcd equals one"


def test_context_distinguishes_stale_memory_and_loaded_knowledge() -> None:
    memory = MemoryManager(challenge_id="c", run_id="r", environment_id="e")
    old = memory.record(call_id="old", kind="fact", text="http://old.example/banner")
    old.status = "stale"
    memory.apply_item(old)
    skills = [{"id": "crypto-triage", "body": "Inspect public parameters"}]
    context = ContextBuilder().build(challenge=Challenge(name="task"), memory=memory, active_skills=skills)
    assert context["key_facts"] == []
    assert context["stale_memory"][0]["text"] == "http://old.example/banner"
    assert context["active_skills"] == skills
    assert "method references" in context["evidence_policy"]


def test_chinese_query_can_retrieve_old_failed_attempt() -> None:
    memory = MemoryManager(challenge_id="c", run_id="r", environment_id="e")
    memory.record(call_id="unrelated", kind="failed_attempt", text="解压命令失败")
    match = memory.record(call_id="target", kind="failed_attempt", text="共享素数假设被否定，最大公因数为一")
    context = ContextBuilder(max_failures=1).build(challenge=Challenge(name="test"), memory=memory, query="共享素数攻击")
    assert context["failed_attempts"][0]["id"] == match.id


def test_reopening_hypothesis_preserves_prior_rejection_in_failure_context() -> None:
    memory = MemoryManager(challenge_id="c", run_id="r", environment_id="e", known_calls=["check"])
    item = memory.record(call_id="start", kind="hypothesis", text="All moduli share a prime")
    memory.revise(item.id, call_id="reject", reason="First gcd equals one", status="rejected", evidence=[{"call_id": "check"}])
    memory.revise(item.id, call_id="reopen", reason="Try a different pair", status="inferred", text="A different pair may share a prime")
    context = ContextBuilder().build(challenge=Challenge(name="rsa"), memory=memory)
    assert context["hypotheses"][0]["text"] == "A different pair may share a prime"
    prior = context["failed_attempts"][0]
    assert prior["id"] == item.id
    assert prior["text"] == "All moduli share a prime"
    assert prior["status"] == "rejected"
    assert prior["historical_revision"] is True
    assert prior["current_status"] == "inferred"
    assert prior["evidence"][0]["call_id"] == "check"


def test_context_compacts_recent_observations_and_enforces_memory_budget() -> None:
    import json
    from alice_ctf.tool_protocol import ToolCall, ToolResult

    memory = MemoryManager(challenge_id="c", run_id="r", environment_id="e", known_calls=["cmd-0"])
    curated = memory.record(
        call_id="curated", kind="fact", status="reported",
        text="Recovered modulus factor candidate p=10007",
        evidence=[{"call_id": "cmd-0"}], step=1,
    )
    for i in range(25):
        call = ToolCall(run_id="r", workspace_id="w", call_id=f"tool-{i}", name="run_command", arguments={"command": f"echo {i}"})
        memory.observe(
            call,
            ToolResult(call_id=call.call_id, tool_name="run_command", status="success", output={"stdout": f"noise-{i}-" + ("z" * 400), "exit_code": 0}),
            step=i + 2,
        )
    large_script = "print('hello')\n" * 3000
    history = [
        {"action": "call_tool", "tool": "write_file", "arguments": {"path": "solve.py", "content": large_script}}
    ]

    context = ContextBuilder(max_memory_chars=2400).build(
        challenge=Challenge(name="rsa"), memory=memory, history=history, query="unrelated query",
    )

    # Uncompacted write_file leak is closed.
    assert len(context["recent_observations"][0]["arguments"]["content"]) < 700
    assert history[0]["arguments"]["content"] == large_script
    # Model-curated fact outranks noisy tool observations and noise hashes are stripped.
    assert context["key_facts"][0]["id"] == curated.id
    assert "challenge_id" not in context["key_facts"][0]
    assert "source_call_id" not in context["key_facts"][0]
    # Total serialized memory stays within budget and tracks omissions.
    memory_payload = json.dumps(
        [context["key_facts"], context["hypotheses"], context["failed_attempts"], context["stale_memory"]],
        ensure_ascii=False,
        separators=(",", ":"),
    )
    assert len(memory_payload) <= 2800
    assert context["omitted_memory_count"] > 0


def test_context_collapses_older_active_skills_and_strips_redundant_metadata() -> None:
    skills = [
        {
            "id": f"skill-{i}",
            "name": f"skill-{i}",
            "title": f"skill-{i}",
            "description": "dup",
            "summary": "dup",
            "metadata": {"keywords": ["a", "b"]},
            "source": {"sha256": "0" * 64},
            "body": f"BODY_{i}_" + ("x" * 1200),
        }
        for i in range(4)
    ]

    context = ContextBuilder(max_active_skills_chars=3000, max_full_active_skills=2).build(
        challenge=Challenge(name="task"), active_skills=skills, include_frame=False,
    )

    assert "goal" not in context
    assert "recent_observations" not in context
    assert "last_observation" not in context
    active = context["active_skills"]
    assert len(active) == 4
    assert active[0]["collapsed"] is True and "body" not in active[0]
    assert active[1]["collapsed"] is True and "body" not in active[1]
    assert "BODY_2_" in active[2]["body"] and "source" not in active[2] and "metadata" not in active[2]
    assert "BODY_3_" in active[3]["body"] and "summary" not in active[3]
