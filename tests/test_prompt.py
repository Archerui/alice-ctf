import json
from pathlib import Path

import pytest

from alice_ctf.prompt import (
    PromptBuilder,
    build_candidate_validation_messages,
    build_repair_messages,
    compact_history,
    parse_sections,
    skill_for_category,
)
from alice_ctf.loop import PlanResult
from alice_ctf.schema import Category, Challenge


def test_prompt_skill_selection() -> None:
    assert skill_for_category(Category.PWN) == "pwn.md"
    assert skill_for_category(Category.UNKNOWN) == "unknown.md"


def test_prompt_injects_category_specific_sandbox_tools() -> None:
    builder = PromptBuilder()
    crypto_system = builder.build_messages(
        challenge=Challenge(name="u", category=Category.CRYPTO),
        file_tree=".",
        history=[],
        last_observation="ok",
        remaining_steps=1,
    )[0]["content"]
    pwn_system = builder.build_messages(
        challenge=Challenge(name="u", category=Category.PWN),
        file_tree=".",
        history=[],
        last_observation="ok",
        remaining_steps=1,
    )[0]["content"]
    web_system = builder.build_messages(
        challenge=Challenge(name="u", category=Category.WEB),
        file_tree=".",
        history=[],
        last_observation="ok",
        remaining_steps=1,
    )[0]["content"]

    assert "{{SANDBOX_TOOLS}}" not in crypto_system
    assert "`sage`" in crypto_system
    assert "`flatter`" in crypto_system
    assert "`msolve`" in crypto_system
    assert "`checksec`" not in crypto_system

    assert "`gdb`" in pwn_system
    assert "`checksec`" in pwn_system
    assert "`sage`" not in pwn_system

    assert "`sqlmap`" in web_system
    assert "`sage`" not in web_system


def test_crypto_skill_prefers_factordb_for_rsa() -> None:
    crypto_skill = Path("src/alice_ctf/prompts/skills/crypto.md").read_text()

    assert "rsa_factordb" in crypto_skill
    assert "https://factordb.com/api" in crypto_skill
    assert "Do not manually retype large RSA constants" in crypto_skill
    assert "Protocol crypto / source-heavy services" in crypto_skill
    assert "Shamir/Feldman/committee protocols" in crypto_skill


def test_pwn_skill_uses_authorized_challenge_wording() -> None:
    pwn_skill = Path("src/alice_ctf/prompts/skills/pwn.md").read_text()

    assert "authorized CTF native-binary puzzle" in pwn_skill
    assert "supplied challenge binary and endpoint" in pwn_skill
    assert "Do not create local test values that match real flag patterns" in pwn_skill


def test_prompt_includes_language_instruction() -> None:
    messages = PromptBuilder().build_planning_messages(
        challenge=Challenge(name="unit", category=Category.CRYPTO),
        file_tree=".",
        history=[],
        last_observation="尚未运行任何命令。",
        remaining_planning_steps=1,
        language="zh",
    )

    combined = "\n".join(message["content"] for message in messages)
    assert "所有自然语言内容必须使用简体中文" in combined
    assert "set_plan" in combined


def test_prompt_includes_notebook() -> None:
    messages = PromptBuilder().build_messages(
        challenge=Challenge(name="unit", category=Category.WEB),
        file_tree=".",
        history=[],
        last_observation="No commands yet.",
        remaining_steps=1,
        notebook="previous attempt: /old returned 404",
        language="en",
    )

    combined = "\n".join(message["content"] for message in messages)
    assert "previous attempt: /old returned 404" in combined
    assert "Current targets in challenge.yml/description are more authoritative" in combined


def test_prompt_includes_active_plan() -> None:
    plan = PlanResult(
        summary="Need automate protocol",
        chosen_strategy="write solve.py",
        steps=["create helper", "connect to service"],
        alternatives=[],
    )
    messages = PromptBuilder().build_messages(
        challenge=Challenge(name="unit", category=Category.CRYPTO),
        file_tree=".",
        history=[],
        last_observation="No commands yet.",
        remaining_steps=1,
        active_plan=plan,
        language="en",
    )

    combined = "\n".join(message["content"] for message in messages)
    assert "Need automate protocol" in combined
    assert "write solve.py" in combined
    assert "The active plan is the anchor" in combined


def test_prompt_adds_live_protocol_guidance() -> None:
    messages = PromptBuilder().build_messages(
        challenge=Challenge(name="unit", category=Category.CRYPTO),
        file_tree=".",
        history=[],
        last_observation="What do you do?\nMSGFROM saloon sheriff COMMITMENTS abc q g c users\nMSGFROM @ sheriff SHARE abc 1 v",
        remaining_steps=1,
        language="en",
    )

    combined = "\n".join(message["content"] for message in messages)
    assert "A live protocol prompt/transcript is available" in combined
    assert "Commitments/share were observed" in combined


def test_repair_prompt_truncates_large_invalid_response() -> None:
    large = "<think>" + ("reasoning " * 1000) + "</think>\n" + '{"action":"run_command","command":"printf ok","rationale":"ok"}'

    messages = build_repair_messages(large, "bad json", language="en")
    user = messages[1]["content"]

    assert "Malformed response excerpt:" in user
    assert len(user) < 4500
    assert '{"action":"run_command"' in user


def test_prompt_truncates_long_history_commands() -> None:
    messages = PromptBuilder().build_messages(
        challenge=Challenge(name="unit", category=Category.CRYPTO),
        file_tree=".",
        history=[
            {
                "action": "run_command",
                "command": "cat > /work/solve.py <<'PY'\n" + ("print('x')\n" * 300) + "PY\npython3 /work/solve.py",
                "observation_excerpt": "ok",
            }
        ],
        last_observation="ok",
        remaining_steps=1,
        language="en",
    )

    combined = "\n".join(message["content"] for message in messages)
    assert "long command omitted from prompt" in combined
    assert len(combined) < 25000


def test_candidate_validation_prompt_truncates_long_commands() -> None:
    long_command = "cat > /work/solve.py <<'PY'\n" + ("print('x')\n" * 300) + "PY\npython3 /work/solve.py"
    candidate = {
        "value": "flag{checked}",
        "source": "stdout",
        "sources": ["stdout"],
        "confidence": 90,
        "status": "accepted",
        "command": long_command,
        "context": "flag{checked}",
        "reasons": ["sole command output"],
    }
    messages = build_candidate_validation_messages(
        challenge=Challenge(name="unit", category=Category.CRYPTO),
        candidate=candidate,
        candidates=[candidate],
        history=[
            {
                "action": "run_command",
                "command": long_command,
                "observation_excerpt": "flag{checked}",
            }
        ],
        last_observation="flag{checked}",
        language="en",
    )

    combined = "\n".join(message["content"] for message in messages)
    assert "long command omitted from prompt" in combined
    assert "command_truncated_for_prompt" in combined
    assert len(combined) < 20000


@pytest.mark.parametrize("planning", [False, True])
def test_prompt_publishes_tool_catalog_and_action_protocol(planning: bool) -> None:
    builder = PromptBuilder()
    tool_specs = [
        {
            "name": "read_file",
            "description": "Read workspace text",
            "input_schema": {"type": "object", "properties": {"path": {"type": "string"}}},
            "output_schema": {"type": "object"},
            "read_only": True,
        }
    ]
    kwargs = {
        "challenge": Challenge(name="unit", category=Category.MISC),
        "file_tree": ".",
        "history": [],
        "last_observation": "No tools yet.",
        "tool_specs": tool_specs,
    }
    if planning:
        messages = builder.build_planning_messages(**kwargs, remaining_planning_steps=1)
    else:
        messages = builder.build_messages(**kwargs, remaining_steps=1)
    content = messages[1]["content"]
    sections = parse_sections(content)
    tools = json.loads(sections["available_tools"])

    assert tools == [
        {
            "name": "read_file",
            "description": "Read workspace text",
            "input_schema": {"type": "object", "properties": {"path": {"type": "string"}}},
            "read_only": True,
        }
    ]
    assert "output_schema" not in tools[0]
    assert '"action":"call_tool"' in sections["allowed_actions"]
    assert '"action":"run_command"' in sections["allowed_actions"]
    assert '"action":"set_plan"' in sections["allowed_actions"]
    assert "host assigns call_id, run_id, and workspace_id" in sections["allowed_actions"]


def test_prompt_truncates_tool_arguments_without_mutating_history() -> None:
    content = "print('large script')\n" * 3000
    history = [
        {
            "action": "call_tool",
            "tool": "write_file",
            "arguments": {"path": "solve.py", "content": content},
            "artifact_ids": ["script-output"],
        }
    ]
    messages = PromptBuilder().build_messages(
        challenge=Challenge(name="unit", category=Category.MISC),
        file_tree=".",
        history=history,
        last_observation="File saved.",
        remaining_steps=1,
    )
    sections = parse_sections(messages[1]["content"])
    entry = json.loads(sections["recent_history"])[0]

    assert entry["arguments"]["path"] == "solve.py"
    assert len(entry["arguments"]["content"]) < 700
    assert "full arguments are in tools.jsonl" in entry["arguments"]["content"]
    assert entry["arguments_truncated_for_prompt"] is True
    assert entry["artifact_ids"] == ["script-output"]
    assert history[0]["arguments"]["content"] == content
    assert "arguments_truncated_for_prompt" not in history[0]


def test_compact_history_truncates_nested_tool_arguments() -> None:
    history = [
        {
            "action": "call_tool",
            "tool": "custom_tool",
            "arguments": {"items": [{"content": "x" * 2000}, {"count": 3}]},
        }
    ]

    compacted = compact_history(history)

    assert len(compacted[0]["arguments"]["items"][0]["content"]) < 700
    assert compacted[0]["arguments"]["items"][1] == {"count": 3}
    assert history[0]["arguments"]["items"][0]["content"] == "x" * 2000


@pytest.mark.parametrize("planning", [False, True])
def test_structured_prompt_loads_only_catalog_and_active_skills(planning: bool) -> None:
    kwargs = {
        "challenge": Challenge(name="rsa", category=Category.CRYPTO),
        "file_tree": ".", "history": [], "last_observation": "Ready",
        "notebook": "legacy notebook is not factual memory",
        "structured_context": {
            "key_facts": [{"text": "early recovered modulus", "status": "reported"}],
            "active_skills": [{"id": "crypto-triage", "body": "loaded skill content"}],
        },
        "skill_catalog": [{"id": "rsa", "description": "RSA inspection"}],
    }
    builder = PromptBuilder()
    messages = builder.build_planning_messages(**kwargs, remaining_planning_steps=1) if planning else builder.build_messages(**kwargs, remaining_steps=1)
    system = messages[0]["content"]
    content = messages[1]["content"]
    sections = parse_sections(content)
    memory = json.loads(sections["structured_memory"])
    catalog = json.loads(sections["skill_catalog"])
    assert "Shamir/Feldman/committee protocols" not in system
    assert "rsa_factordb" not in system
    assert "legacy notebook is not factual memory" not in content
    assert "notebook" not in sections
    assert memory["key_facts"][0]["text"] == "early recovered modulus"
    assert "loaded skill content" in sections["active_skills"]
    assert catalog[0]["description"] == "RSA inspection"
    assert "load_skill" in sections["policies"]


def test_structured_prompt_deduplicates_frame_caps_observation_and_compacts_catalog() -> None:
    builder = PromptBuilder()
    plan = PlanResult(summary="Plan", chosen_strategy="Coppersmith", steps=["run"], alternatives=[])
    long_obs = (
        "HEAD_OBSERVATION\n"
        + ("M" * 40000)
        + "\nArtifacts (use read_artifact for full output): [{\"artifact_id\": \""
        + ("a" * 32)
        + "\"}]\nFlag candidates:\n- flag{tail_visible}"
    )
    structured_ctx = {
        "goal": {"name": "rsa"},
        "plan": {"summary": "Plan", "chosen_strategy": "Coppersmith", "steps": ["run"], "alternatives": []},
        "key_facts": [{"id": "m1", "text": "n=17"}],
        "recent_observations": [{"command": "huge"}],
        "last_observation": long_obs,
        "evidence_policy": "duplicate policy",
    }
    catalog = [
        {
            "id": "lattice-cryptanalysis",
            "name": "lattice-cryptanalysis",
            "title": "lattice-cryptanalysis",
            "category": "crypto",
            "description": "LLL/BKZ/Coppersmith",
            "summary": "LLL/BKZ/Coppersmith",
            "source": {"sha256": "f" * 64},
        }
    ]

    messages = builder.build_messages(
        challenge=Challenge(name="rsa", category=Category.CRYPTO),
        file_tree="chall.py",
        history=[],
        last_observation=long_obs,
        remaining_steps=5,
        active_plan=plan,
        structured_context=structured_ctx,
        skill_catalog=catalog,
    )
    sections = parse_sections(messages[1]["content"])
    memory = json.loads(sections["structured_memory"])
    plan_section = json.loads(sections["active_plan"])
    catalog_section = json.loads(sections["skill_catalog"])

    # Duplicate frame fields are removed from structured_context without mutating caller input.
    assert "goal" not in memory
    assert "recent_observations" not in memory
    assert "last_observation" not in memory
    assert "evidence_policy" not in memory
    assert plan_section["chosen_strategy"] == "Coppersmith"
    assert "last_observation" in structured_ctx

    # Long last_observation is head+tail capped while keeping artifact IDs and candidates at the tail.
    assert len(sections["last_observation"]) <= 10000
    assert "HEAD_OBSERVATION" in sections["last_observation"]
    assert ("a" * 32) in sections["last_observation"]
    assert "flag{tail_visible}" in sections["last_observation"]

    # Skill catalog drops duplicate summary/source/sha256 metadata.
    assert catalog_section == [
        {"id": "lattice-cryptanalysis", "category": "crypto", "description": "LLL/BKZ/Coppersmith"}
    ]


def test_prompt_keeps_static_prefix_identical_across_steps_and_uses_compact_json() -> None:
    builder = PromptBuilder()
    challenge = Challenge(name="rsa-cache", category=Category.CRYPTO, description="Factor n")
    tool_specs = [{"name": "run_command", "description": "Run cmd", "input_schema": {"type": "object"}}]
    catalog = [{"id": "crypto", "category": "crypto", "description": "Crypto workflow"}]
    step1 = builder.build_messages(
        challenge=challenge, file_tree="chall.py", history=[], last_observation="step 1 obs",
        remaining_steps=50, tool_specs=tool_specs, structured_context={"key_facts": []}, skill_catalog=catalog,
        initial_file_tree="chall.py",
    )
    step2 = builder.build_messages(
        challenge=challenge, file_tree="chall.py\nsolve.py", history=[{"action": "run_command", "command": "ls"}],
        last_observation="step 2 obs", remaining_steps=49, tool_specs=tool_specs,
        structured_context={"key_facts": [{"id": "m1", "text": "fact"}]}, skill_catalog=catalog,
        initial_file_tree="chall.py",
    )
    assert step1[0]["content"] == step2[0]["content"]
    u1, u2 = step1[1]["content"], step2[1]["content"]
    # Compact JSON without indent=2 whitespace bloat.
    assert '\n  "challenge":' not in u1
    # Static prefix through challenge + initial_files stays byte-for-byte identical even when solve.py is added!
    marker = "<initial_files>\nchall.py\n</initial_files>"
    assert marker in u1 and marker in u2
    end = u1.index(marker) + len(marker)
    assert u1[:end] == u2[:end]
    assert "Added: solve.py" in parse_sections(u2)["workspace_changes"]
    # Static fields appear strictly before volatile fields.
    assert u1.index("<available_tools>") < u1.index("<challenge>") < u1.index("<last_observation>") < u1.index("<status>")


def test_compact_history_truncates_call_tools_arguments_and_commands() -> None:
    long_text = "x" * 2000
    history = [
        {
            "action": "call_tools",
            "calls": [
                {"tool": "edit_file", "arguments": {"path": "solve.py", "old_text": "a", "new_text": long_text}},
                {"tool": "run_command", "command": "python3 -c '" + long_text + "'"},
            ],
        }
    ]
    compacted = compact_history(history)
    calls = compacted[0]["calls"]
    assert len(calls[0]["arguments"]["new_text"]) < 700
    assert calls[0]["arguments_truncated_for_prompt"] is True
    assert len(calls[1]["command"]) < 700
    assert calls[1]["command_truncated_for_prompt"] is True
    assert history[0]["calls"][0]["arguments"]["new_text"] == long_text
