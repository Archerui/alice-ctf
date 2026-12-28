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
    cases = [{"id": "known-pattern", "source": "crypto.md", "key_insight": "Check gcd"}]
    context = ContextBuilder().build(challenge=Challenge(name="task"), memory=memory, active_skills=skills, retrieved_cases=cases)
    assert context["key_facts"] == []
    assert context["stale_memory"][0]["text"] == "http://old.example/banner"
    assert context["active_skills"] == skills
    assert context["retrieved_cases"] == cases
    assert "not current answers" in context["evidence_policy"]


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
