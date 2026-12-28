"""Build solver context from evidence memory rather than a history tail alone."""

from __future__ import annotations

from dataclasses import dataclass
import json
import re
from typing import Any, Iterable

from .memory import MemoryItem, MemoryManager
from .schema import Challenge


def terms(text: str) -> set[str]:
    """Match code identifiers and Chinese fragments without a remote model."""
    result = set(re.findall(r"[a-z0-9_]{2,}", text.lower()))
    for fragment in re.findall(r"[\u4e00-\u9fff]+", text):
        result.add(fragment)
        result.update(fragment[index:index + 2] for index in range(len(fragment) - 1))
    return result


@dataclass
class ContextBuilder:
    max_facts: int = 30
    max_hypotheses: int = 20
    max_failures: int = 20
    recent_history_items: int = 6

    def build(
        self, *, challenge: Challenge | dict[str, Any],
        plan: Any = None, memory: MemoryManager | Iterable[MemoryItem | dict[str, Any]] = (),
        active_skills: list[dict[str, Any]] | None = None,
        retrieved_cases: list[dict[str, Any]] | None = None,
        history: list[dict[str, Any]] | None = None,
        last_observation: str = "", query: str | None = None,
    ) -> dict[str, Any]:
        challenge_data = challenge.as_prompt_dict() if isinstance(challenge, Challenge) else challenge
        if plan is not None and not isinstance(plan, dict):
            plan = {key: getattr(plan, key, None) for key in ("summary", "chosen_strategy", "steps", "alternatives")}
        raw_items = memory.items if isinstance(memory, MemoryManager) else memory
        items = [MemoryItem.model_validate(item) for item in raw_items]
        # A caller cannot accidentally mix task memories in a normal manager;
        # list callers must retain their explicit challenge scope as well.
        query_text = query if query is not None else json.dumps({
            "challenge": challenge_data, "plan": plan, "last_observation": last_observation,
        }, ensure_ascii=False)
        query_terms = terms(query_text)

        def rank(item: MemoryItem) -> tuple[int, int, int]:
            overlap = len(query_terms & terms(item.text + " " + " ".join(item.tags)))
            # Relevant old evidence outranks unrelated recent chatter. Stable
            # sort retains discovery order when relevance and status tie.
            evidence_score = len(item.evidence) + (2 if item.status == "verified" else 0)
            return overlap, evidence_score, -item.step

        active = [item for item in items if item.status != "stale"]
        facts = [item for item in active if item.kind in {"fact", "artifact"} and item.status not in {"failed", "rejected"}]
        hypotheses = [item for item in active if item.kind == "hypothesis" and item.status not in {"failed", "rejected"}]
        failures = [item for item in active if item.kind == "failed_attempt" or item.status in {"failed", "rejected"}]
        historical_failures: dict[str, dict[str, Any]] = {}
        for item in active:
            if item.status in {"failed", "rejected"}:
                continue
            for index, revision in enumerate(item.revisions):
                if revision.status not in {"failed", "rejected"}:
                    continue
                # A revised/reopened hypothesis must not hide the earlier
                # rejection from the failure section. Retain the actual memory
                # ID so follow-up revisions can still address this memory.
                historical_failures[item.id] = {
                    "historical_revision": True,
                    "revision_call_id": revision.call_id,
                    "current_status": item.status,
                }
                failures.append(item.model_copy(update={
                    "text": revision.text, "status": revision.status,
                    "evidence": revision.evidence, "step": revision.step,
                    "revisions": item.revisions[:index + 1],
                }))
                break

        def select(values: list[MemoryItem], limit: int) -> list[dict[str, Any]]:
            return [item.model_dump(mode="json") for item in sorted(values, key=rank, reverse=True)[:limit]]

        selected_failures = select(failures, self.max_failures)
        for failure in selected_failures:
            failure.update(historical_failures.get(failure["id"], {}))

        return {
            "goal": {"name": challenge_data.get("name"), "description": challenge_data.get("description"), "remote": challenge_data.get("remote")},
            "plan": plan,
            "key_facts": select(facts, self.max_facts),
            "hypotheses": select(hypotheses, self.max_hypotheses),
            "failed_attempts": selected_failures,
            "stale_memory": select([item for item in items if item.status == "stale"], self.max_failures),
            "active_skills": active_skills or [],
            "retrieved_cases": retrieved_cases or [],
            "recent_observations": (history or [])[-self.recent_history_items:],
            "last_observation": last_observation,
            "memory_count": len(items),
            "evidence_policy": (
                "observed records what a tool returned, not the truth of embedded claims. "
                "reported/inferred entries are model interpretations; only an independent verifier can verify. "
                "Read cited artifacts for original evidence. Rejected/failed approaches remain visible; "
                "read_artifact accepts current-run artifacts only. Imported source_run_id references "
                "require fresh current-run checks; a human can inspect original artifacts in the source run directory. "
                "retry only with new evidence. Stale entries require revalidation and retain original targets. "
                "Cases are method references: historical flags, endpoints, keys and values are not current answers."
            ),
        }
