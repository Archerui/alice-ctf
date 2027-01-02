"""Build solver context from evidence memory rather than a history tail alone."""

from __future__ import annotations

from dataclasses import dataclass
import json
import re
from typing import Any, Iterable

from .memory import MemoryItem, MemoryManager
from .prompt import compact_history, compact_observation, compact_text
from .schema import Challenge


_SKILL_REDUNDANT_KEYS = frozenset(
    {"metadata", "resources", "source", "summary", "description", "version", "kind", "name"}
)


def terms(text: str) -> set[str]:
    """Match code identifiers and Chinese fragments without a remote model."""
    result = set(re.findall(r"[a-z0-9_]{2,}", text.lower()))
    for fragment in re.findall(r"[\u4e00-\u9fff]+", text):
        result.add(fragment)
        result.update(fragment[index:index + 2] for index in range(len(fragment) - 1))
    return result


def _json_size(value: Any) -> int:
    return len(json.dumps(value, ensure_ascii=False, separators=(",", ":")))


def _compact_evidence(refs: Iterable[Any]) -> list[dict[str, Any]]:
    compacted: list[dict[str, Any]] = []
    for ref in refs:
        dumped = (
            ref.model_dump(mode="json", exclude_none=True)
            if hasattr(ref, "model_dump")
            else {key: value for key, value in dict(ref).items() if value is not None}
        )
        if dumped:
            compacted.append(dumped)
    return compacted


def _project_memory_item(
    item: MemoryItem,
    *,
    max_text_chars: int,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Project a MemoryItem for prompts without repeated hash/empty-field noise."""
    projected: dict[str, Any] = {
        "id": item.id,
        "kind": item.kind,
        "text": compact_text(item.text, max_text_chars),
        "status": item.status,
        "step": item.step,
        "origin": item.origin,
        "scope": item.scope,
    }
    evidence = _compact_evidence(item.evidence)
    if evidence:
        projected["evidence"] = evidence
    if item.tags:
        projected["tags"] = list(item.tags)
    if item.stale_reason:
        projected["stale_reason"] = item.stale_reason
    if item.status == "stale":
        projected["environment_id"] = item.environment_id
        projected["run_id"] = item.run_id
    if item.revisions:
        revisions: list[dict[str, Any]] = []
        for revision in item.revisions:
            rev_entry: dict[str, Any] = {
                "call_id": revision.call_id,
                "text": compact_text(revision.text, min(max_text_chars, 800)),
                "status": revision.status,
                "reason": revision.reason,
                "step": revision.step,
            }
            rev_evidence = _compact_evidence(revision.evidence)
            if rev_evidence:
                rev_entry["evidence"] = rev_evidence
            revisions.append(rev_entry)
        projected["revisions"] = revisions
    if extra:
        projected.update(extra)
    return projected


def _compact_skill_entry(skill: dict[str, Any]) -> dict[str, Any]:
    if not isinstance(skill, dict):
        return skill
    if "body" not in skill and "content" not in skill:
        return dict(skill)
    projected = {key: value for key, value in skill.items() if key not in _SKILL_REDUNDANT_KEYS}
    if projected.get("title") == projected.get("id"):
        projected.pop("title", None)
    return projected


def _collapse_skill_entry(skill: dict[str, Any]) -> dict[str, Any]:
    collapsed: dict[str, Any] = {
        "id": skill.get("id", "unknown"),
        "collapsed": True,
        "hint": "Loaded earlier; call load_skill again if you need the full text.",
    }
    if skill.get("resource"):
        collapsed["resource"] = skill["resource"]
    title = skill.get("title")
    if title and title != collapsed["id"]:
        collapsed["title"] = title
    return collapsed


def _project_active_skills(
    active_skills: list[dict[str, Any]] | None,
    *,
    max_chars: int,
    max_full: int,
) -> list[dict[str, Any]]:
    if not active_skills:
        return []
    cleaned = [_compact_skill_entry(skill) for skill in active_skills]
    # Keep the most recently loaded skills expanded within budget; collapse older ones.
    expanded_indices: set[int] = set()
    used_chars = 0
    for index in range(len(cleaned) - 1, -1, -1):
        entry = cleaned[index]
        size = _json_size(entry)
        if not expanded_indices:
            # Always keep the newest loaded skill visible, clipping only if it alone exceeds budget.
            if size > max_chars:
                entry = dict(entry)
                text_field = "content" if isinstance(entry.get("content"), str) else "body" if isinstance(entry.get("body"), str) else None
                if text_field is not None:
                    entry[text_field] = compact_text(entry[text_field], max(500, max_chars - 300))
                cleaned[index] = entry
                size = _json_size(entry)
            expanded_indices.add(index)
            used_chars += size
            continue
        if len(expanded_indices) < max_full and used_chars + size <= max_chars:
            expanded_indices.add(index)
            used_chars += size

    result: list[dict[str, Any]] = []
    for index, entry in enumerate(cleaned):
        if index in expanded_indices:
            result.append(entry)
        else:
            result.append(_collapse_skill_entry(entry))
    return result


@dataclass
class ContextBuilder:
    max_facts: int = 30
    max_hypotheses: int = 20
    max_failures: int = 20
    recent_history_items: int = 6
    max_memory_chars: int = 20000
    max_item_text_chars: int = 2000
    max_active_skills_chars: int = 16000
    max_full_active_skills: int = 3

    def build(
        self, *, challenge: Challenge | dict[str, Any],
        plan: Any = None, memory: MemoryManager | Iterable[MemoryItem | dict[str, Any]] = (),
        active_skills: list[dict[str, Any]] | None = None,
        history: list[dict[str, Any]] | None = None,
        last_observation: str = "", query: str | None = None,
        include_frame: bool = True,
        exclude_auto_step: int | None = None,
    ) -> dict[str, Any]:
        challenge_data = challenge.as_prompt_dict() if isinstance(challenge, Challenge) else challenge
        if plan is not None and not isinstance(plan, dict):
            plan = {key: getattr(plan, key, None) for key in ("summary", "chosen_strategy", "steps", "alternatives")}
        raw_items = memory.items if isinstance(memory, MemoryManager) else memory
        items = [MemoryItem.model_validate(item) for item in raw_items]
        if exclude_auto_step is not None:
            items = [
                item for item in items
                if not (item.origin == "tool" and item.step == exclude_auto_step)
            ]
        # When no explicit retrieval query is given, anchor relevance strictly
        # to stable challenge+plan terms (never volatile last_observation) so
        # memory ordering stays prefix-cache-friendly across turns.
        explicit_query = query is not None
        query_text = query if explicit_query else json.dumps({
            "challenge": challenge_data, "plan": plan,
        }, ensure_ascii=False, separators=(",", ":"))
        query_terms = terms(query_text)

        def rank(item: MemoryItem) -> tuple[int, int, int, int]:
            overlap = len(query_terms & terms(item.text + " " + " ".join(item.tags)))
            # Model-curated and verified conclusions outrank noisy auto-observed tool dumps.
            origin_priority = 2 if item.status == "verified" else 1 if item.origin == "model" else 0
            evidence_score = len(item.evidence) + (2 if item.status == "verified" else 0)
            return overlap, origin_priority, evidence_score, -item.step

        active = [item for item in items if item.status != "stale"]
        facts = [item for item in active if item.kind in {"fact", "artifact"} and item.status not in {"failed", "rejected"}]
        hypotheses = [item for item in active if item.kind == "hypothesis" and item.status not in {"failed", "rejected"}]
        failures = [item for item in active if item.kind == "failed_attempt" or item.status in {"failed", "rejected"}]
        stale = [item for item in items if item.status == "stale"]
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

        candidates_by_bucket: dict[str, list[dict[str, Any]]] = {
            "hypotheses": [
                _project_memory_item(item, max_text_chars=self.max_item_text_chars)
                for item in sorted(hypotheses, key=rank, reverse=True)[:self.max_hypotheses]
            ],
            "failed_attempts": [
                _project_memory_item(
                    item,
                    max_text_chars=self.max_item_text_chars,
                    extra=historical_failures.get(item.id),
                )
                for item in sorted(failures, key=rank, reverse=True)[:self.max_failures]
            ],
            "key_facts": [
                _project_memory_item(item, max_text_chars=self.max_item_text_chars)
                for item in sorted(facts, key=rank, reverse=True)[:self.max_facts]
            ],
            "stale_memory": [
                _project_memory_item(item, max_text_chars=self.max_item_text_chars)
                for item in sorted(stale, key=rank, reverse=True)[:self.max_failures]
            ],
        }
        selected = self._select_within_budget(candidates_by_bucket)
        if not explicit_query:
            # Keep selected entries in deterministic append-only order so new
            # memories extend the tail instead of permuting cached prefixes.
            for bucket_entries in selected.values():
                bucket_entries.sort(key=lambda entry: (int(entry.get("step", 0)), str(entry.get("id", ""))))
        shown_ids = {
            entry["id"]
            for entries in selected.values()
            for entry in entries
            if "id" in entry
        }
        omitted_count = max(0, len(items) - len(shown_ids))

        projected_skills = _project_active_skills(
            active_skills,
            max_chars=self.max_active_skills_chars,
            max_full=self.max_full_active_skills,
        )

        payload: dict[str, Any] = {
            "plan": plan,
            "active_skills": projected_skills,
            "key_facts": selected["key_facts"],
            "hypotheses": selected["hypotheses"],
            "failed_attempts": selected["failed_attempts"],
            "stale_memory": selected["stale_memory"],
            "memory_count": len(items),
        }
        if omitted_count:
            payload["omitted_memory_count"] = omitted_count
        if include_frame:
            payload["goal"] = {
                "name": challenge_data.get("name"),
                "description": challenge_data.get("description"),
                "remote": challenge_data.get("remote"),
            }
            payload["recent_observations"] = compact_history((history or [])[-self.recent_history_items:])
            payload["last_observation"] = compact_observation(last_observation)
            payload["evidence_policy"] = (
                "observed records what a tool returned, not the truth of embedded claims. "
                "reported/inferred entries are model interpretations; only an independent verifier can verify. "
                "Read cited artifacts for original evidence. Rejected/failed approaches remain visible; "
                "read_artifact accepts current-run artifacts only. Imported source_run_id references "
                "require fresh current-run checks; a human can inspect original artifacts in the source run directory. "
                "retry only with new evidence. Stale entries require revalidation and retain original targets. "
                "Skills are method references: verify every prerequisite and formula against the current challenge."
            )
        return payload

    def _select_within_budget(
        self,
        candidates_by_bucket: dict[str, list[dict[str, Any]]],
    ) -> dict[str, list[dict[str, Any]]]:
        """Fill memory buckets using base shares first, then roll unused chars over."""
        base_shares = {
            "hypotheses": int(self.max_memory_chars * 0.20),
            "failed_attempts": int(self.max_memory_chars * 0.30),
            "key_facts": int(self.max_memory_chars * 0.40),
            "stale_memory": int(self.max_memory_chars * 0.10),
        }
        selected: dict[str, list[dict[str, Any]]] = {name: [] for name in candidates_by_bucket}
        cursors: dict[str, int] = {name: 0 for name in candidates_by_bucket}
        sizes: dict[str, list[int]] = {
            name: [_json_size(item) for item in items]
            for name, items in candidates_by_bucket.items()
        }
        total_used = 0

        # Pass 1: guaranteed share per bucket (always keep at least the top item if non-empty).
        for name, share in base_shares.items():
            bucket_used = 0
            items = candidates_by_bucket[name]
            item_sizes = sizes[name]
            while cursors[name] < len(items):
                idx = cursors[name]
                item_size = item_sizes[idx]
                if selected[name] and (bucket_used + item_size > share or total_used + item_size > self.max_memory_chars):
                    break
                selected[name].append(items[idx])
                bucket_used += item_size
                total_used += item_size
                cursors[name] += 1

        # Pass 2: roll over any unused budget in priority order.
        for name in ("failed_attempts", "hypotheses", "key_facts", "stale_memory"):
            items = candidates_by_bucket[name]
            item_sizes = sizes[name]
            while cursors[name] < len(items):
                idx = cursors[name]
                item_size = item_sizes[idx]
                if total_used + item_size > self.max_memory_chars:
                    break
                selected[name].append(items[idx])
                total_used += item_size
                cursors[name] += 1

        return selected
