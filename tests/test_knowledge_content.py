"""Integrity checks for migrated knowledge, without model or remote calls."""

from __future__ import annotations

import hashlib
import json
import re
import tomllib
from pathlib import Path

import pytest
import yaml


ROOT = Path(__file__).resolve().parents[1]
PACKAGE = ROOT / "src" / "alice_ctf"
LIBRARY = PACKAGE / "knowledge"
SKILLS = LIBRARY / "skills"
CASES = LIBRARY / "cases"
SKILL_IDS = {
    "general", "unknown", "crypto", "web", "pwn", "rev", "forensics", "misc",
    "rsa-factorization", "prng-analysis", "reduced-aes-integral",
    "protocol-transcript", "web-session",
}
CASE_IDS = {
    "rsa-known-factor-decryption", "reduced-aes-delta-set",
    "async-protocol-transcript",
}


def read_skill(skill_id: str) -> tuple[dict, str]:
    text = (SKILLS / skill_id / "SKILL.md").read_text(encoding="utf-8")
    delimiter, frontmatter, body = text.split("---", 2)
    assert not delimiter.strip()
    return yaml.safe_load(frontmatter), body


def assert_source(source: dict) -> list[str]:
    path = ROOT / source["path"]
    assert path.resolve().is_relative_to(PACKAGE / "prompts" / "skills")
    raw = path.read_bytes()
    assert hashlib.sha256(raw).hexdigest() == source["sha256"]
    lines = raw.decode("utf-8").splitlines()
    start, end = source["start_line"], source["end_line"]
    assert 1 <= start <= end <= len(lines)
    assert source["section"] == lines[start - 1]
    return lines


def test_library_inventory_and_original_sources() -> None:
    assert {p.parent.name for p in SKILLS.glob("*/SKILL.md")} == SKILL_IDS
    assert {p.stem for p in CASES.glob("*.yml")} == CASE_IDS
    origins = {
        json.loads(read_skill(skill_id)[0]["metadata"]["source"])["path"]
        for skill_id in SKILL_IDS
    }
    assert origins == {
        f"src/alice_ctf/prompts/skills/{category}.md"
        for category in ("general", "unknown", "crypto", "web", "pwn", "rev", "forensics", "misc")
    }


@pytest.mark.parametrize("skill_id", sorted(SKILL_IDS))
def test_skill_metadata_provenance_and_reference_content(skill_id: str) -> None:
    front, body = read_skill(skill_id)
    assert front["name"] == skill_id
    assert re.fullmatch(r"[a-z0-9]+(?:-[a-z0-9]+)*", skill_id)
    assert len(skill_id) <= 64
    assert isinstance(front["description"], str)
    assert 1 <= len(front["description"]) <= 1024
    metadata = front["metadata"]
    assert all(isinstance(key, str) and isinstance(value, str) for key, value in metadata.items())
    assert json.loads(metadata["keywords"])
    source = json.loads(metadata["source"])
    original_lines = assert_source(source)
    assert "## 适用前提" in body
    assert "## 工作流" in body
    assert "验证" in body and "失败" in body
    resources = json.loads(metadata["resources"])
    assert resources
    for relative in resources:
        resource = SKILLS / skill_id / relative
        assert resource.resolve().is_relative_to(SKILLS / skill_id)
        text = resource.read_text(encoding="utf-8")
        assert source["path"] in text and source["sha256"] in text
        blocks = re.split(r"^## 原文 (\d+)–(\d+) 行\n\n", text, flags=re.MULTILINE)
        assert len(blocks) > 1
        for start, end, excerpt in zip(blocks[1::3], blocks[2::3], blocks[3::3], strict=True):
            assert source["start_line"] <= int(start) <= int(end) <= source["end_line"]
            assert excerpt.rstrip() == "\n".join(original_lines[int(start) - 1:int(end)]).rstrip()


@pytest.mark.parametrize("case_id", sorted(CASE_IDS))
def test_method_examples_do_not_claim_actual_run_evidence(case_id: str) -> None:
    case = yaml.safe_load((CASES / f"{case_id}.yml").read_text(encoding="utf-8"))
    assert case["id"] == case_id
    assert case["kind"] == "method_example"
    assert case["status"] == case["verification"]["status"] == "unverified"
    assert case["version"] == 1
    for field in ("summary", "keywords", "observed_features", "prerequisites", "key_insight", "solution_steps"):
        assert case[field]
    assert "未执行" in case["verification"]["method"]
    assert case["verification"]["evidence"] == []
    assert case["failed_attempts"] == []
    assert case["artifact_refs"] == []
    assert not ({"flag", "recovered_key", "secret", "run_id"} & case.keys())
    assert case["skill_ids"] and set(case["skill_ids"]) <= SKILL_IDS
    assert_source(case["source"])


def test_incompatible_background_and_fake_flag_examples_not_migrated() -> None:
    _, general = read_skill("general")
    general_reference = (SKILLS / "general" / "references" / "checklist.md").read_text(encoding="utf-8")
    pwn_reference = (SKILLS / "pwn" / "references" / "checklist.md").read_text(encoding="utf-8")
    assert "独立的临时 Docker 容器" in general
    assert "不要跨工具调用使用后台 PID" in general
    assert "start it in the background" not in general_reference
    assert "flag{local_test_flag}" not in pwn_reference


def test_packaged_distribution_includes_all_knowledge_files() -> None:
    config = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    patterns = config["tool"]["setuptools"]["package-data"]["alice_ctf"]
    files = [LIBRARY / "README.md", *SKILLS.glob("*/SKILL.md"), *SKILLS.glob("*/references/*.md"), *CASES.glob("*.yml")]
    assert len(files) == 30
    for path in files:
        relative = path.relative_to(PACKAGE)
        assert any(relative.match(pattern) for pattern in patterns), relative
