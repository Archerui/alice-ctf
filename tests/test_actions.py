import pytest

from alice_ctf.actions import CallToolAction, FinishAction, RunCommandAction, SetPlanAction, parse_action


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
