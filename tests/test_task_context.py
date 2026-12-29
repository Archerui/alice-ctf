"""Full graph memory/retrieval checks with no model, network or Docker cost."""

import json
from pathlib import Path

import pytest

from alice_ctf.executor import CommandResult
from alice_ctf.graph_runtime import GraphRuntime
from alice_ctf.logger import RunLogger
from alice_ctf.loop import AgentLoop
from alice_ctf.notebook import NOTEBOOK_FILENAME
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


def user_payload(messages):
    text = messages[-1]["content"]
    return json.loads(text[text.index("{"):])


def test_discover_load_resource_and_case_survive_history_and_resume(tmp_path):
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
        tool("search_cases", query="RSA FactorDB"),
        tool("read_case", case_id="rsa-known-factor-decryption"),
        tool("list_files"), KeyboardInterrupt(),
    )
    loop = make_loop(tmp_path, model)
    with pytest.raises(KeyboardInterrupt):
        loop.run()
    initial = user_payload(model.messages[0])
    assert len(initial["available_tools"]) == 12
    assert len(initial["skill_catalog"]) == len(loop.knowledge.catalog())
    assert len(initial["skill_catalog"]) >= 13
    assert any(item["id"] == "rsa-factorization" for item in initial["skill_catalog"])
    assert all("body" not in item for item in initial["skill_catalog"])
    assert initial["structured_context"]["active_skills"] == []
    assert all(entry.status == "success" for entry in loop.state.tool_history)
    later = user_payload(model.messages[-1])
    assert len(later["recent_history"]) == 6
    assert all(entry.get("tool") != "record_memory" for entry in later["recent_history"])
    context = later["structured_context"]
    assert any(item["text"] == "RSA modulus is 77" for item in context["key_facts"])
    rejected = next(item for item in context["failed_attempts"] if item["status"] == "rejected")
    assert rejected["revisions"][0]["text"] == "Single-byte XOR may work"
    assert len(context["active_skills"]) == 2
    assert [item["id"] for item in context["retrieved_cases"]] == ["rsa-known-factor-decryption"]
    case = context["retrieved_cases"][0]
    assert case["status"] == "unverified"
    assert case["source"]["sha256"]
    resumed_model = Model(tool("list_files"), FINISH)
    resumed = make_loop(tmp_path, resumed_model, resume=loop.logger.run_dir)
    def forbidden(*_args, **_kwargs):
        raise AssertionError("Loaded knowledge must come from the checkpoint")
    resumed.knowledge.load_skill = forbidden
    resumed.knowledge.read_case = forbidden
    resumed.knowledge.catalog = forbidden
    assert resumed.run().status == "done"
    assert resumed.state.active_skills == loop.state.active_skills
    assert resumed.state.retrieved_cases == loop.state.retrieved_cases
    assert "RSA modulus is 77" in resumed_model.messages[0][-1]["content"]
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


def test_success_exports_unverified_draft_outside_searchable_library(tmp_path):
    (tmp_path / "answer.txt").write_text("flag{fixture_value}")
    loop = make_loop(tmp_path, Model(
        tool("read_file", path="answer.txt"),
        '{"action":"submit_flag","flag":"flag{fixture_value}"}',
        '{"verdict":"trusted","confidence":99,"rationale":"Fake validation","risk":""}',
    ))
    assert loop.run().status == "success"
    draft = json.loads((loop.logger.run_dir / "case_draft.yaml").read_text())
    assert draft["status"] == "draft"
    assert draft["verification"]["status"] == "requires_review"
    assert draft["memory"][0]["evidence"][0]["call_id"] == draft["tool_history"][0]["call_id"]
    assert loop.knowledge.search_cases(draft["id"]) == []
    draft_path = loop.logger.run_dir / "case_draft.yaml"
    draft_path.write_text("Reviewer edits must be preserved\n")
    resumed = make_loop(tmp_path, Model(), resume=loop.logger.run_dir)
    assert resumed.run().status == "success"
    assert draft_path.read_text() == "Reviewer edits must be preserved\n"


def test_planning_uses_same_memory_and_progressive_skills(tmp_path):
    loop = make_loop(tmp_path, Model(
        tool("load_skill", skill_id="crypto"),
        '{"action":"set_plan","summary":"Inspect crypto","chosen_strategy":"RSA triage","steps":["Inspect parameters"]}',
        FINISH,
    ), planning_steps=2)
    loop.run()
    assert "crypto" in loop.state.active_skills
    assert build_context(loop)["active_skills"][0]["id"] == "crypto"
    assert user_payload(loop.llm.messages[-1])["structured_context"]["plan"]["chosen_strategy"] == "RSA triage"


def test_search_cases_does_not_pollute_retrieved_cases(tmp_path):
    model = Model(
        tool("search_cases", query="RSA delta ACK"),
        tool("list_files"),
        tool("read_case", case_id="rsa-known-factor-decryption"),
        FINISH,
    )
    loop = make_loop(tmp_path, model)
    assert loop.run().status == "done"
    assert len(loop.state.knowledge_queries) == 1
    assert loop.state.knowledge_queries[0]["tool"] == "search_cases"
    assert len(loop.state.knowledge_queries[0]["results"]) >= 2
    after_search = user_payload(model.messages[1])["structured_context"]
    assert after_search["retrieved_cases"] == []
    after_read = user_payload(model.messages[3])["structured_context"]
    assert [item["id"] for item in after_read["retrieved_cases"]] == ["rsa-known-factor-decryption"]
    assert after_read["retrieved_cases"][0]["solution_steps"]
