import pytest

from alice_ctf.actions import (
    CallToolAction,
    CallToolsAction,
    FinishAction,
    MAX_PARALLEL_TOOL_CALLS,
    RunCommandAction,
    SetPlanAction,
    parse_action,
)


def test_parse_action_accepts_fenced_json() -> None:
    action = parse_action(
        '```json\n{"action":"run_command","command":"file ./chall","rationale":"inspect"}\n```'
    )

    assert isinstance(action, RunCommandAction)
    assert action.command == "file ./chall"


def test_parse_action_accepts_finish() -> None:
    action = parse_action('{"action":"finish","status":"give_up","rationale":"stuck"}')

    assert isinstance(action, FinishAction)


def test_parse_action_rejects_unknown_action() -> None:
    with pytest.raises(Exception):
        parse_action('{"action":"dance"}')


def test_parse_action_accepts_set_plan() -> None:
    action = parse_action(
        '{"action":"set_plan","summary":"triage","chosen_strategy":"inspect files",'
        '"steps":["ls","file"],"alternatives":["remote"],"rationale":"cheap first"}'
    )

    assert isinstance(action, SetPlanAction)
    assert action.steps == ["ls", "file"]


def test_parse_action_extracts_first_valid_json_after_thinking_text() -> None:
    action = parse_action(
        "<think>I will inspect files.</think>\n"
        '{"action":"run_command","command":"printf ok","rationale":"inspect"}'
        '{"action":"run_command","command":"printf duplicate","rationale":"duplicate"}'
    )

    assert isinstance(action, RunCommandAction)
    assert action.command == "printf ok"


def test_parse_action_skips_non_action_json() -> None:
    action = parse_action(
        'notes {"not_action": true}\n'
        '{"action":"finish","status":"give_up","rationale":"done"}'
    )

    assert isinstance(action, FinishAction)
    assert action.rationale == "done"


def test_parse_action_accepts_structured_tool_call() -> None:
    action = parse_action(
        '{"action":"call_tool","tool":"read_file",'
        '"arguments":{"path":"solve.py","start_line":4},"rationale":"inspect"}'
    )

    assert isinstance(action, CallToolAction)
    assert action.tool == "read_file"
    assert action.arguments == {"path": "solve.py", "start_line": 4}
    assert action.rationale == "inspect"


def test_parse_action_defaults_tool_arguments() -> None:
    action = parse_action('{"action":"call_tool","tool":"list_files"}')

    assert isinstance(action, CallToolAction)
    assert action.arguments == {}


@pytest.mark.parametrize(
    "text",
    [
        '{"action":"call_tool","tool":""}',
        '{"action":"call_tool","tool":"read_file","arguments":["solve.py"]}',
    ],
)
def test_parse_action_rejects_invalid_tool_call_shape(text: str) -> None:
    with pytest.raises(Exception):
        parse_action(text)


def test_parse_action_accepts_deepseek_dsml_run_command() -> None:
    raw = (
        "\n<｜｜DSML｜｜ calls>\n"
        '<｜｜DSML｜｜ invoke name="run_command">\n'
        '<｜｜DSML｜｜ parameter name="command" string="true">python3 -c \'print({"k": 1})\'</｜｜DSML｜｜ parameter>\n'
        '<｜｜DSML｜｜ parameter name="rationale" string="true">Inspect JSON output</｜｜DSML｜｜ parameter>\n'
        "</｜｜DSML｜｜ invoke>\n"
        "</｜｜DSML｜｜ calls>\n"
    )
    action = parse_action(raw)

    assert isinstance(action, RunCommandAction)
    assert action.command == 'python3 -c \'print({"k": 1})\''
    assert action.rationale == "Inspect JSON output"


def test_parse_action_accepts_deepseek_dsml_tool_invoke_with_typed_params() -> None:
    raw = (
        "<｜DSML｜ calls>\n"
        '<｜DSML｜ invoke name="write_file">\n'
        '<｜DSML｜ parameter name="path" string="true">solve.py</｜DSML｜ parameter>\n'
        '<｜DSML｜ parameter name="content" string="true">'
        'sample = {"action": "finish", "status": "done"}\nprint(sample)\n'
        "</｜DSML｜ parameter>\n"
        '<｜DSML｜ parameter name="overwrite" string="false">false</｜DSML｜ parameter>\n'
        "</｜DSML｜ invoke>\n"
        "</｜DSML｜ calls>"
    )
    action = parse_action(raw)

    assert isinstance(action, CallToolAction)
    assert action.tool == "write_file"
    assert action.arguments == {
        "path": "solve.py",
        "content": 'sample = {"action": "finish", "status": "done"}\nprint(sample)\n',
        "overwrite": False,
    }
    assert action.rationale == ""


def test_parse_team_worker_action_accepts_dsml() -> None:
    from alice_ctf.team_protocol import TeamCallToolAction, parse_worker_action

    raw = (
        "<|DSML| calls>\n"
        '<|DSML| invoke name="read_file">\n'
        '<|DSML| parameter name="path" string="true">chall.py</|DSML| parameter>\n'
        '<|DSML| parameter name="start_line" string="false">10</|DSML| parameter>\n'
        '<|DSML| parameter name="rationale" string="true">Read source</|DSML| parameter>\n'
        "</|DSML| invoke>\n"
        "</|DSML| calls>"
    )
    action = parse_worker_action(raw)

    assert isinstance(action, TeamCallToolAction)
    assert action.tool == "read_file"
    assert action.arguments == {"path": "chall.py", "start_line": 10}
    assert action.rationale == "Read source"


def test_parse_action_accepts_call_tools_and_enforces_bounds() -> None:
    action = parse_action(
        '{"action":"call_tools","calls":['
        '{"tool":"read_file","arguments":{"path":"a.py"}},'
        '{"tool":"read_file","arguments":{"path":"b.py"}}'
        '],"rationale":"Read both files in parallel"}'
    )
    assert isinstance(action, CallToolsAction)
    assert [call.tool for call in action.calls] == ["read_file", "read_file"]
    assert action.calls[1].arguments == {"path": "b.py"}

    with pytest.raises(Exception):
        parse_action('{"action":"call_tools","calls":[]}')

    too_many = ",".join('{"tool":"list_files","arguments":{}}' for _ in range(MAX_PARALLEL_TOOL_CALLS + 1))
    with pytest.raises(Exception):
        parse_action(f'{{"action":"call_tools","calls":[{too_many}]}}')


def test_parse_action_aggregates_multiple_dsml_invokes_into_call_tools() -> None:
    raw = (
        "<｜DSML｜ calls>\n"
        '<｜DSML｜ invoke name="read_file">\n'
        '<｜DSML｜ parameter name="path" string="true">a.py</｜DSML｜ parameter>\n'
        '<｜DSML｜ parameter name="rationale" string="true">Read a</｜DSML｜ parameter>\n'
        "</｜DSML｜ invoke>\n"
        '<｜DSML｜ invoke name="run_command">\n'
        '<｜DSML｜ parameter name="command" string="true">python3 a.py</｜DSML｜ parameter>\n'
        '<｜DSML｜ parameter name="rationale" string="true">Run a</｜DSML｜ parameter>\n'
        "</｜DSML｜ invoke>\n"
        "</｜DSML｜ calls>"
    )
    action = parse_action(raw)
    assert isinstance(action, CallToolsAction)
    assert len(action.calls) == 2
    assert action.calls[0].tool == "read_file"
    assert action.calls[0].arguments == {"path": "a.py"}
    assert action.calls[1].tool == "run_command"
    assert action.calls[1].arguments == {"command": "python3 a.py"}
    assert action.rationale == "Read a; Run a"


def test_parse_team_worker_action_accepts_call_tools_and_multi_dsml() -> None:
    from alice_ctf.team_protocol import (
        DEFAULT_WORKER_TOOLS,
        TeamCallToolsAction,
        parse_verifier_action,
        parse_worker_action,
    )

    assert "edit_file" in DEFAULT_WORKER_TOOLS
    parsed = parse_worker_action(
        '{"action":"call_tools","calls":['
        '{"tool":"read_file","arguments":{"path":"a.py"}},'
        '{"tool":"edit_file","arguments":{"path":"solve.py","old_text":"1","new_text":"2"}}'
        '],"rationale":"Read and edit"}'
    )
    assert isinstance(parsed, TeamCallToolsAction)
    assert [c.tool for c in parsed.calls] == ["read_file", "edit_file"]

    raw = (
        "<|DSML| calls>\n"
        '<|DSML| invoke name="read_file"><|DSML| parameter name="path" string="true">x.py</|DSML| parameter></|DSML| invoke>\n'
        '<|DSML| invoke name="read_file"><|DSML| parameter name="path" string="true">y.py</|DSML| parameter></|DSML| invoke>\n'
        "</|DSML| calls>"
    )
    verified = parse_verifier_action(raw)
    assert isinstance(verified, TeamCallToolsAction)
    assert [c.arguments["path"] for c in verified.calls] == ["x.py", "y.py"]
