"""Integrity checks for packaged knowledge, without model or remote calls."""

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
MIGRATED_SKILL_IDS = {
    "general", "unknown", "crypto", "web", "pwn", "rev", "forensics", "misc",
    "rsa-factorization", "prng-analysis", "reduced-aes-integral",
    "protocol-transcript", "web-session",
}
MIGRATED_CASE_IDS = {
    "rsa-known-factor-decryption", "reduced-aes-delta-set",
    "async-protocol-transcript",
}


def discover_skill_ids() -> list[str]:
    return sorted(p.parent.name for p in SKILLS.glob("*/SKILL.md"))


def discover_case_paths() -> dict[str, Path]:
    paths: dict[str, Path] = {}
    for path in sorted((*CASES.glob("*.yml"), *CASES.glob("*.yaml"))):
        assert path.stem not in paths, f"Duplicate case ID across extensions: {path.stem}"
        paths[path.stem] = path
    return paths


ALL_SKILL_IDS = set(discover_skill_ids())
ALL_CASE_PATHS = discover_case_paths()
ALL_CASE_IDS = set(ALL_CASE_PATHS)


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
    skill_dirs = {p.name for p in SKILLS.iterdir() if p.is_dir() and not p.name.startswith(".")}
    assert ALL_SKILL_IDS == skill_dirs
    assert MIGRATED_SKILL_IDS <= ALL_SKILL_IDS

    case_files = [p for p in CASES.iterdir() if p.is_file() and not p.name.startswith(".")]
    assert all(p.suffix in {".yml", ".yaml"} for p in case_files)
    assert ALL_CASE_IDS == {p.stem for p in case_files}
    assert MIGRATED_CASE_IDS <= ALL_CASE_IDS

    origins = {
        json.loads(read_skill(skill_id)[0]["metadata"]["source"])["path"]
        for skill_id in MIGRATED_SKILL_IDS
    }
    assert origins == {
        f"src/alice_ctf/prompts/skills/{category}.md"
        for category in ("general", "unknown", "crypto", "web", "pwn", "rev", "forensics", "misc")
    }


@pytest.mark.parametrize("skill_id", sorted(ALL_SKILL_IDS))
def test_skill_metadata_provenance_and_resources(skill_id: str) -> None:
    front, body = read_skill(skill_id)
    assert front["name"] == skill_id
    assert re.fullmatch(r"[a-z0-9]+(?:-[a-z0-9]+)*", skill_id)
    assert len(skill_id) <= 64
    assert isinstance(front["description"], str)
    assert 1 <= len(front["description"]) <= 1024
    metadata = front["metadata"]
    assert all(isinstance(key, str) and isinstance(value, str) for key, value in metadata.items())
    keywords = json.loads(metadata["keywords"])
    assert isinstance(keywords, list) and keywords and all(isinstance(item, str) for item in keywords)
    source = json.loads(metadata["source"])
    resources = json.loads(metadata.get("resources", "[]"))
    assert isinstance(resources, list) and all(isinstance(item, str) for item in resources)
    for relative in resources:
        resource = SKILLS / skill_id / relative
        assert resource.resolve().is_relative_to(SKILLS / skill_id)
        assert resource.is_file()

    if skill_id in MIGRATED_SKILL_IDS:
        original_lines = assert_source(source)
        assert "## Prerequisites" in body
        assert "## Workflow" in body
        assert "## Verification and Failure Handling" in body
        assert resources
        for relative in resources:
            text = (SKILLS / skill_id / relative).read_text(encoding="utf-8")
            assert source["path"] in text and source["sha256"] in text
            blocks = re.split(r"^## Original lines (\d+)–(\d+)\n\n", text, flags=re.MULTILINE)
            assert len(blocks) > 1
            for start, end, excerpt in zip(blocks[1::3], blocks[2::3], blocks[3::3], strict=True):
                assert source["start_line"] <= int(start) <= int(end) <= source["end_line"]
                assert excerpt.rstrip() == "\n".join(original_lines[int(start) - 1:int(end)]).rstrip()
    else:
        assert isinstance(source, dict)
        assert source.get("type")
        assert source.get("reference")
        assert "## Prerequisites" in body
        assert "## Workflow" in body
        assert "## Verification" in body


@pytest.mark.parametrize("case_id", sorted(ALL_CASE_IDS))
def test_method_examples_structure_and_verification(case_id: str) -> None:
    case = yaml.safe_load(ALL_CASE_PATHS[case_id].read_text(encoding="utf-8"))
    assert case["id"] == case_id
    assert case["kind"] == "method_example"
    assert case["status"] == case["verification"]["status"] == "unverified"
    assert case["version"] == 1
    for field in ("summary", "keywords", "observed_features", "prerequisites", "key_insight", "solution_steps"):
        assert case[field]
    assert case["verification"]["evidence"] == []
    assert case["artifact_refs"] == []
    assert not ({"flag", "recovered_key", "secret", "run_id"} & case.keys())
    assert case["skill_ids"] and set(case["skill_ids"]) <= ALL_SKILL_IDS

    if case_id in MIGRATED_CASE_IDS:
        assert "has not been executed" in case["verification"]["method"]
        assert case["failed_attempts"] == []
        assert set(case["skill_ids"]) <= MIGRATED_SKILL_IDS
        assert_source(case["source"])
    else:
        assert isinstance(case["source"], dict)
        assert case["source"].get("type")
        assert case["source"].get("reference")


def test_incompatible_background_and_fake_flag_examples_not_migrated() -> None:
    _, general = read_skill("general")
    general_reference = (SKILLS / "general" / "references" / "checklist.md").read_text(encoding="utf-8")
    pwn_reference = (SKILLS / "pwn" / "references" / "checklist.md").read_text(encoding="utf-8")
    assert "separate temporary Docker container" in general
    assert "Do not rely on a background PID" in general
    assert "start it in the background" not in general_reference
    assert "flag{local_test_flag}" not in pwn_reference


def test_packaged_distribution_includes_all_knowledge_files() -> None:
    config = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    patterns = config["tool"]["setuptools"]["package-data"]["alice_ctf"]
    files = sorted(
        path for path in LIBRARY.rglob("*")
        if path.is_file() and not any(part.startswith(".") for part in path.relative_to(LIBRARY).parts)
    )
    assert len(files) >= 30
    assert (LIBRARY / "README.md") in files
    for path in files:
        relative = path.relative_to(PACKAGE)
        assert any(relative.match(pattern) for pattern in patterns), relative
