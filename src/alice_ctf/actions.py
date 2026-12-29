from __future__ import annotations

import json
import re
from typing import Annotated, Any, Literal

from pydantic import BaseModel, Field, TypeAdapter


class RunCommandAction(BaseModel):
    action: Literal["run_command"]
    command: str = Field(min_length=1)
    rationale: str = ""


class CallToolAction(BaseModel):
    action: Literal["call_tool"]
    tool: str = Field(min_length=1)
    arguments: dict[str, Any] = Field(default_factory=dict)
    rationale: str = ""


class SubmitFlagAction(BaseModel):
    action: Literal["submit_flag"]
    flag: str = Field(min_length=1)
    rationale: str = ""


class FinishAction(BaseModel):
    action: Literal["finish"]
    status: Literal["give_up", "done", "error"] = "give_up"
    rationale: str = ""


class SetPlanAction(BaseModel):
    action: Literal["set_plan"]
    summary: str = Field(min_length=1)
    chosen_strategy: str = Field(min_length=1)
    steps: list[str] = Field(default_factory=list)
    alternatives: list[str] = Field(default_factory=list)
    rationale: str = ""


AgentAction = Annotated[
    CallToolAction | RunCommandAction | SubmitFlagAction | FinishAction | SetPlanAction,
    Field(discriminator="action"),
]

ACTION_ADAPTER = TypeAdapter(AgentAction)

_DSML_TAG = r"(?:\uff5c|\|)+DSML(?:\uff5c|\|)+"
_DSML_INVOKE_RE = re.compile(
    rf"<{_DSML_TAG}\s+invoke\s+name=\"([^\"]+)\"\s*>(.*?)</{_DSML_TAG}\s+invoke\s*>",
    re.DOTALL,
)
_DSML_PARAM_RE = re.compile(
    rf"<{_DSML_TAG}\s+parameter\s+name=\"([^\"]+)\"(?:\s+string=\"(true|false)\")?\s*>(.*?)</{_DSML_TAG}\s+parameter\s*>",
    re.DOTALL,
)
_DIRECT_ACTION_NAMES = {
    "run_command",
    "call_tool",
    "set_plan",
    "submit_flag",
    "finish",
    "finish_worker",
    "finish_verification",
    "dispatch",
    "verify",
    "cancel",
}


def parse_dsml_action(text: str) -> dict[str, Any] | None:
    """Parse DeepSeek native DSML tool-call markup into an action dictionary."""
    match = _DSML_INVOKE_RE.search(text)
    if not match:
        return None
    name = match.group(1).strip()
    body = match.group(2)
    params: dict[str, Any] = {}
    for param in _DSML_PARAM_RE.finditer(body):
        key = param.group(1).strip()
        is_string = param.group(2)
        raw_value = param.group(3)
        if is_string == "false":
            try:
                value: Any = json.loads(raw_value.strip())
            except json.JSONDecodeError:
                value = raw_value
        else:
            value = raw_value
        params[key] = value
    if name in _DIRECT_ACTION_NAMES:
        return {"action": name, **params}
    rationale = params.pop("rationale", "")
    if not isinstance(rationale, str):
        rationale = str(rationale)
    return {
        "action": "call_tool",
        "tool": name,
        "arguments": params,
        "rationale": rationale,
    }


def extract_json_object(text: str) -> str:
    stripped = text.strip()
    fence = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", stripped, re.DOTALL)
    if fence:
        return fence.group(1)
    if stripped.startswith("{") and stripped.endswith("}"):
        return stripped
    start = stripped.find("{")
    end = stripped.rfind("}")
    if start != -1 and end != -1 and end > start:
        return stripped[start : end + 1]
    return stripped


def iter_json_objects(text: str):
    decoder = json.JSONDecoder()
    for index, char in enumerate(text):
        if char != "{":
            continue
        try:
            value, _end = decoder.raw_decode(text[index:])
        except json.JSONDecodeError:
            continue
        if isinstance(value, dict):
            yield value


def parse_action(text: str) -> AgentAction:
    errors: list[Exception] = []
    stripped = text.strip()
    if not stripped.startswith("{"):
        dsml = parse_dsml_action(text)
        if dsml is not None:
            try:
                return ACTION_ADAPTER.validate_python(dsml)
            except Exception as exc:
                errors.append(exc)

    try:
        data = json.loads(extract_json_object(text))
        return ACTION_ADAPTER.validate_python(data)
    except Exception as exc:
        errors.append(exc)

    for data in iter_json_objects(text):
        try:
            return ACTION_ADAPTER.validate_python(data)
        except Exception as exc:
            errors.append(exc)

    if errors:
        raise errors[0]
    raise ValueError("No JSON object found in model response")


def action_schema_hint() -> str:
    return (
        'Return exactly one JSON object: '
        '{"action":"call_tool","tool":"read_file","arguments":{"path":"solve.py"},'
        '"rationale":"..."}, '
        '{"action":"run_command","command":"...","rationale":"..."}, '
        '{"action":"set_plan","summary":"...","chosen_strategy":"...",'
        '"steps":["..."],"alternatives":["..."],"rationale":"..."}, '
        '{"action":"submit_flag","flag":"flag{...}","rationale":"..."}, '
        'or {"action":"finish","status":"give_up","rationale":"..."}. '
        'For call_tool, choose a tool and arguments from available_tools. '
        'The host assigns call_id, run_id, and workspace_id; do not generate them.'
    )


def planning_action_schema_hint() -> str:
    return (
        'Return exactly one JSON object. During planning you may use '
        '{"action":"call_tool","tool":"read_file","arguments":{"path":"chall.py"},'
        '"rationale":"..."} from available_tools, or '
        '{"action":"run_command","command":"...","rationale":"..."} to inspect '
        'the challenge, or finish planning with '
        '{"action":"set_plan","summary":"...","chosen_strategy":"...",'
        '"steps":["..."],"alternatives":["..."],"rationale":"..."}. '
        'The host assigns call_id, run_id, and workspace_id; do not generate them.'
    )
