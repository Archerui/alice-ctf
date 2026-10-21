"""Knowledge and memory adapters for the shared validated tool protocol."""

from __future__ import annotations

from typing import Any, Callable

from pydantic import BaseModel, ConfigDict, Field

from .knowledge import KnowledgeStore
from .memory import MemoryManager, RecordMemoryInput, ReviseMemoryInput
from .tool_protocol import ToolCall
from .tools import ToolExecution, ToolRegistry


class SearchKnowledgeInput(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    query: str = Field(min_length=1, max_length=512)
    category: str | None = None
    limit: int = Field(default=5, ge=1, le=20)


class SearchKnowledgeOutput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    results: list[dict[str, Any]]


class LoadSkillInput(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    skill_id: str = Field(min_length=1, max_length=96)
    resource: str | None = None


class LoadSkillOutput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    skill: dict[str, Any]


class ReadCaseInput(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    case_id: str = Field(min_length=1, max_length=96)


class ReadCaseOutput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    case: dict[str, Any]


class MemoryOutput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    item: dict[str, Any]


def register_knowledge_tools(
    registry: ToolRegistry,
    knowledge: KnowledgeStore,
    memory: Callable[[], MemoryManager],
    step: Callable[[], int],
) -> None:
    """Handlers return values; the graph commits memory changes in observe.

    A completed ledger result therefore suffices to replay an interrupted
    graph node without repeating a mutation or depending on a live manager.
    """
    def search_skills(args: SearchKnowledgeInput, _call: ToolCall) -> ToolExecution:
        return ToolExecution(SearchKnowledgeOutput(results=knowledge.search_skills(**args.model_dump())), [])

    def load_skill(args: LoadSkillInput, _call: ToolCall) -> ToolExecution:
        return ToolExecution(LoadSkillOutput(skill=knowledge.load_skill(**args.model_dump())), [])

    def search_cases(args: SearchKnowledgeInput, _call: ToolCall) -> ToolExecution:
        return ToolExecution(SearchKnowledgeOutput(results=knowledge.search_cases(**args.model_dump())), [])

    def read_case(args: ReadCaseInput, _call: ToolCall) -> ToolExecution:
        return ToolExecution(ReadCaseOutput(case=knowledge.read_case(**args.model_dump())), [])

    def record_memory(args: RecordMemoryInput, call: ToolCall) -> ToolExecution:
        item = memory().clone().record(call_id=call.call_id, step=step(), **args.model_dump())
        return ToolExecution(MemoryOutput(item=item.model_dump(mode="json")), [])

    def revise_memory(args: ReviseMemoryInput, call: ToolCall) -> ToolExecution:
        item = memory().clone().revise(call_id=call.call_id, step=step(), **args.model_dump())
        return ToolExecution(MemoryOutput(item=item.model_dump(mode="json")), [])

    for name, description, input_model, output_model, handler, read_only in (
        ("search_skills", "Find reusable workflows by current subproblem and observed features; returns matching evidence and source locations.", SearchKnowledgeInput, SearchKnowledgeOutput, search_skills, True),
        ("load_skill", "Load a Skill body, or one listed resource by relative resource path. Loaded content remains in task context.", LoadSkillInput, LoadSkillOutput, load_skill, True),
        ("search_cases", "Retrieve related cases as method references, using current observations. Historical flags and endpoints are not current answers.", SearchKnowledgeInput, SearchKnowledgeOutput, search_cases, True),
        ("read_case", "Read a case with provenance, prerequisites, verification status and associated skills.", ReadCaseInput, ReadCaseOutput, read_case, True),
        ("record_memory", "Record a fact, hypothesis, failed attempt or artifact reference. Cite existing call/artifact IDs. Model reports cannot self-verify; local scope needs original attachment path and SHA-256.", RecordMemoryInput, MemoryOutput, record_memory, False),
        ("revise_memory", "Revise or reject an existing memory with a reason; preserves the original text and evidence as revisions.", ReviseMemoryInput, MemoryOutput, revise_memory, False),
    ):
        registry.register(name, description, input_model, output_model, handler, read_only)
