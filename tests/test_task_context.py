"""Full graph memory/retrieval checks with no model, network or Docker cost."""

import json
from pathlib import Path

import pytest

from alice_ctf.executor import CommandResult
from alice_ctf.graph_runtime import GraphRuntime
from alice_ctf.logger import RunLogger
from alice_ctf.loop import AgentLoop
from alice_ctf.notebook import NOTEBOOK_FILENAME
from alice_ctf.prompt import parse_sections
from alice_ctf.schema import Category, Challenge, Limits
from alice_ctf.task_context import build_context


FINISH = '{"action":"finish","status":"done","rationale":"Local checks finished."}'


class Model:
    def __init__(self, *responses):
        self.responses = list(responses)
        self.messages = []

    def complete(self, messages, **_kwargs):
        self.messages.append(messages)
        response = self.responses.pop(0)
        if isinstance(response, BaseException):
            raise response
        return response(messages) if callable(response) else response


class Executor:
    def run(self, command, *_args, **_kwargs):
        return CommandResult(command, 0, "remote banner evidence", "", 0.01)


def tool(name, **arguments):
    return json.dumps({"action": "call_tool", "tool": name, "arguments": arguments})


def make_loop(path, model, *, resume=None, remote=None, description=None, planning_steps=0):
    return AgentLoop(
        challenge=Challenge(name="memory-fixture", category=Category.CRYPTO,
                            limits=Limits(max_steps=20), remote=remote, description=description),
        challenge_dir=path, llm=model, executor=Executor(), planning_steps=planning_steps,
        logger=RunLogger(resume) if resume else None, resume=resume is not None,
    )


def anchor_sections(messages):
    return parse_sections(messages[1]["content"])


def test_discover_load_resource_survives_history_and_resume(tmp_path):
    (tmp_path / "cipher.txt").write_text("early RSA evidence: n = 77")

    def record_fact(_messages):
        call_id = loop.state.tool_history[0].call_id
        return tool("record_memory", kind="fact", status="reported", text="RSA modulus is 77",
                    evidence=[{"call_id": call_id}], tags=["RSA", "modulus"])

    def reject_hypothesis(_messages):
        item = next(item for item in loop.state.memory_items if item["kind"] == "hypothesis")
        return tool("revise_memory", memory_id=item["id"], status="rejected",
                    text="Single-byte XOR hypothesis rejected", reason="Input is an RSA modulus")

    model = Model(
        tool("read_file", path="cipher.txt"), record_fact,
        tool("record_memory", kind="hypothesis", text="Single-byte XOR may work"), reject_hypothesis,
        tool("search_skills", query="RSA FactorDB"),
        tool("load_skill", skill_id="rsa-factorization"),
        tool("load_skill", skill_id="rsa-factorization", resource="references/checklist.md"),
        tool("list_files"),
        tool("list_files"),
        tool("list_files"), KeyboardInterrupt(),
    )
    loop = make_loop(tmp_path, model)
    with pytest.raises(KeyboardInterrupt):
        loop.run()
    initial = anchor_sections(model.messages[0])
    available_tools = json.loads(initial["available_tools"])
    skill_catalog = json.loads(initial["skill_catalog"])
    assert len(available_tools) == 11
    assert any(item["name"] == "edit_file" for item in available_tools)
    assert len(skill_catalog) == len(loop.knowledge.catalog())
    assert len(skill_catalog) >= 18
    assert any(item["id"] == "rsa-factorization" for item in skill_catalog)
    assert all("body" not in item for item in skill_catalog)
    assert "active_skills" not in initial
    assert all(entry.status == "success" for entry in loop.state.tool_history)
    # Multi-turn append-only conversation preserves exact prefix across steps!
    assert len(model.messages[-1]) == 2 + 2 * 10
    assert model.messages[-1][:2] == model.messages[0][:2]
    # Structured context built from state retains early facts, rejected revisions, and both loaded skills.
    context = build_context(loop)
    assert any(item["text"] == "RSA modulus is 77" for item in context["key_facts"])
    rejected = next(item for item in context["failed_attempts"] if item["status"] == "rejected")
    assert rejected["revisions"][0]["text"] == "Single-byte XOR may work"
    assert len(context["active_skills"]) == 2
    resumed_model = Model(tool("list_files"), FINISH)
    resumed = make_loop(tmp_path, resumed_model, resume=loop.logger.run_dir)
    def forbidden(*_args, **_kwargs):
        raise AssertionError("Loaded knowledge must come from the checkpoint")
    resumed.knowledge.load_skill = forbidden
    resumed.knowledge.catalog = forbidden
    assert resumed.run().status == "done"
    assert resumed.state.active_skills == loop.state.active_skills
    # Resumed multi-turn conversation still contains the recorded fact in its persisted turns!
    assert any("RSA modulus is 77" in msg["content"] for msg in resumed_model.messages[0])
    published = json.loads((loop.logger.run_dir / "memory.json").read_text())
    assert published["items"] == resumed.state.memory_items
    assert "Structured memory" in (tmp_path / NOTEBOOK_FILENAME).read_text()


@pytest.mark.parametrize("crash_node", ["execute_tool", "observe"])
def test_memory_commit_replays_ledger_without_duplicate_or_premature_archive(tmp_path, monkeypatch, crash_node):
    loop = make_loop(tmp_path, Model(tool("record_memory", kind="hypothesis", text="Try RSA common factors")))
    original = getattr(GraphRuntime, crash_node)

    def crash(self):
        original(self)
        raise KeyboardInterrupt("after node work, before checkpoint")

    monkeypatch.setattr(GraphRuntime, crash_node, crash)
    with pytest.raises(KeyboardInterrupt):
        loop.run()
    archive = json.loads((tmp_path / ".alice" / "memory.json").read_text())
    assert archive["items"] == []
    monkeypatch.setattr(GraphRuntime, crash_node, original)
    resumed = make_loop(tmp_path, Model(FINISH), resume=loop.logger.run_dir)

    def forbidden(_call):
        raise AssertionError("Completed memory tool must not run twice")

    resumed.tools.execute = forbidden
    assert resumed.run().status == "done"
    assert len(resumed.state.memory_items) == 1
    assert resumed.state.memory_items[0]["text"] == "Try RSA common factors"
    archive = json.loads((tmp_path / ".alice" / "memory.json").read_text())
    assert len(archive["items"]) == 1


@pytest.mark.parametrize("description_template", ["Open http://{host}:1234/task", "Connect with nc {host} {port}"])
def test_new_run_keeps_local_evidence_and_marks_changed_remote_stale(tmp_path, description_template):
    (tmp_path / "source.txt").write_text("fixed attachment evidence")
    first = make_loop(tmp_path, Model(tool("read_file", path="source.txt"),
                                    tool("run_command", command="inspect_remote"), FINISH),
                      remote="nc old.example 1234",
                      description=description_template.format(host="old.example", port=1234))
    first.run()
    second = make_loop(tmp_path, Model(FINISH), remote="nc new.example 5678",
                       description=description_template.format(host="new.example", port=5678))
    second.run()
    assert first.state.challenge_id == second.state.challenge_id
    assert first.state.environment_id != second.state.environment_id
    local = next(item for item in second.state.memory_items if item["scope"] == "local")
    remote = next(item for item in second.state.memory_items if item["scope"] == "remote")
    assert local["status"] == "observed"
    assert remote["status"] == "stale"
    assert remote["environment_id"] == first.state.environment_id
    assert "old.example" in (tmp_path / NOTEBOOK_FILENAME).read_text()
    assert "new.example" in (tmp_path / NOTEBOOK_FILENAME).read_text()
    (tmp_path / "source.txt").write_text("different task attachment")
    changed = make_loop(tmp_path, Model(FINISH), remote="nc new.example 5678")
    changed.run()
    assert changed.state.challenge_id != second.state.challenge_id
    assert changed.state.memory_items == []


def test_read_of_modified_work_file_is_not_evidence_of_original_attachment(tmp_path):
    (tmp_path / "input.txt").write_text("original")
    first = make_loop(tmp_path, Model(tool("write_file", path="input.txt", content="modified", overwrite=True),
                                    tool("read_file", path="input.txt"), FINISH))
    first.run()
    reading = next(item for item in first.state.memory_items if item["tags"] == ["read_file"])
    assert all(ref["attachment_path"] is None for ref in reading["evidence"])
    second = make_loop(tmp_path, Model(FINISH))
    second.run()
    assert next(item for item in second.state.memory_items if item["id"] == reading["id"])["status"] == "stale"


def test_rejected_self_verification_and_unknown_evidence_do_not_enter_memory(tmp_path):
    loop = make_loop(tmp_path, Model(
        tool("record_memory", kind="fact", status="verified", text="trust me"),
        tool("record_memory", kind="fact", status="reported", text="invented evidence",
             evidence=[{"call_id": "missing-call"}]), FINISH,
    ))
    loop.run()
    assert [record.status for record in loop.state.tool_history] == ["error", "error"]
    assert len(loop.state.memory_items) == 2
    assert all(item["kind"] == "failed_attempt" and item["origin"] == "tool"
               for item in loop.state.memory_items)
    assert all(item["status"] == "failed" for item in loop.state.memory_items)


def test_success_does_not_emit_case_draft(tmp_path):
    (tmp_path / "answer.txt").write_text("flag{fixture_value}")
    loop = make_loop(tmp_path, Model(
        tool("read_file", path="answer.txt"),
        '{"action":"submit_flag","flag":"flag{fixture_value}"}',
        '{"verdict":"trusted","confidence":99,"rationale":"Fake validation","risk":""}',
    ))
    assert loop.run().status == "success"
    assert not (loop.logger.run_dir / "case_draft.yaml").exists()


def test_planning_uses_same_memory_and_progressive_skills(tmp_path):
    loop = make_loop(tmp_path, Model(
        tool("load_skill", skill_id="crypto"),
        '{"action":"set_plan","summary":"Inspect crypto","chosen_strategy":"RSA triage","steps":["Inspect parameters"]}',
        FINISH,
    ), planning_steps=2)
    loop.run()
    assert "crypto" in loop.state.active_skills
    assert build_context(loop)["active_skills"][0]["id"] == "crypto"
    # Entering solve phase after planning starts a new solve epoch anchor containing the active plan.
    solve_anchor = anchor_sections(loop.llm.messages[-1])
    assert json.loads(solve_anchor["active_plan"])["chosen_strategy"] == "RSA triage"


def test_search_skills_does_not_pollute_active_skills(tmp_path):
    model = Model(
        tool("search_skills", query="RSA delta ACK"),
        tool("list_files"),
        tool("load_skill", skill_id="rsa-factorization"),
        FINISH,
    )
    loop = make_loop(tmp_path, model)
    assert loop.run().status == "done"
    assert len(loop.state.knowledge_queries) == 1
    assert loop.state.knowledge_queries[0]["tool"] == "search_skills"
    assert len(loop.state.knowledge_queries[0]["results"]) >= 2
    assert "active_skills" not in anchor_sections(model.messages[1])
    assert [item["id"] for item in build_context(loop)["active_skills"]] == ["rsa-factorization"]
    assert build_context(loop)["active_skills"][0]["body"]
    # Loaded skill body is directly visible in the turn observation after load_skill.
    assert "Loaded skill: rsa-factorization" in model.messages[3][-1]["content"]
