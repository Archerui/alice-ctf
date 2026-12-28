import hashlib
import json
import os
import sqlite3
from pathlib import Path

import pytest
import yaml

from alice_ctf.knowledge import KnowledgeStore, tokenize


def write_skill(library: Path, name: str = "crypto", **overrides) -> Path:
    directory = library / "skills" / name
    directory.mkdir(parents=True, exist_ok=True)
    frontmatter = {
        "name": name,
        "description": "RSA cryptanalysis workflow" if name == "crypto" else "Web session analysis",
        "metadata": {
            "category": name,
            "keywords": ["RSA", "密码学"] if name == "crypto" else ["HTTP", "会话"],
            "source": {"path": "prompts/skills/crypto.md", "section": "RSA checklist", "start_line": 25,
                       "end_line": 70, "sha256": "a" * 64},
            "resources": ["references/checklist.md"],
        },
    }
    frontmatter.update(overrides)
    path = directory / "SKILL.md"
    path.write_text("---\n" + yaml.safe_dump(frontmatter, allow_unicode=True, sort_keys=False)
                    + "---\n# Workflow\nLoad the checklist after selecting a hypothesis.\n", encoding="utf-8")
    resource = directory / "references" / "checklist.md"
    resource.parent.mkdir(exist_ok=True)
    resource.write_text(
        "# RSA checks\nCompute shared_prime_probe with gcd(n1, n2).\n共享素数可恢复私钥。\n"
        "## Evidence\nVerify by re-encryption.\n" if name == "crypto"
        else "# Session checks\nInspect HTTP cookies and redirects.\n", encoding="utf-8")
    return path


def write_case(library: Path, **overrides) -> Path:
    data = {
        "id": "rsa-method", "title": "RSA known-factor method", "category": "crypto",
        "kind": "method_example", "status": "unverified", "summary": "从已知因子恢复 RSA 明文的流程示例。",
        "observed_features": ["n, e and c are available"], "prerequisites": ["Known factor p"],
        "key_insight": "Derive private exponent from the factors.",
        "solution_steps": ["Compute phi", "Decrypt", "Check encryption of recovered plaintext"],
        "failed_attempts": [], "verification": {"status": "unverified", "method": "Re-encryption check required"},
        "skill_ids": ["crypto"], "keywords": ["RSA", "已知因子"], "version": 1,
        "source": {"path": "prompts/skills/crypto.md", "section": "RSA checklist", "start_line": 25,
                   "end_line": 70, "sha256": "a" * 64},
    }
    data.update(overrides)
    path = library / "cases" / "rsa-method.yml"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(data, allow_unicode=True, sort_keys=False), encoding="utf-8")
    return path


@pytest.fixture
def knowledge(tmp_path: Path) -> tuple[KnowledgeStore, Path]:
    library = tmp_path / "library"
    write_skill(library)
    write_skill(library, "web")
    write_case(library)
    store = KnowledgeStore(tmp_path / "run" / "knowledge.sqlite", library)
    store.catalog()
    return store, library


def test_catalog_discloses_metadata_without_workflow_or_resources(knowledge) -> None:
    store, _ = knowledge
    catalog = store.catalog()
    assert [item["id"] for item in catalog] == ["crypto", "web"]
    assert all("body" not in item and "content" not in item for item in catalog)
    assert catalog[0]["source"]["origin"]["section"] == "RSA checklist"
    assert len(catalog[0]["source"]["sha256"]) == 64


def test_constructing_store_does_not_read_library_or_write_index(tmp_path: Path) -> None:
    index = tmp_path / "run" / "knowledge.sqlite"
    store = KnowledgeStore(index, tmp_path / "missing-library")
    assert not index.parent.exists()
    with pytest.raises(ValueError, match="directory does not exist"):
        store.catalog()
    assert not index.parent.exists()


@pytest.mark.parametrize("query", ["RSA", "rsa", "密码学", "共享素数", "shared_prime_probe", "sharedPrimeProbe"])
def test_english_chinese_and_code_search(knowledge, query: str) -> None:
    store, _ = knowledge
    results = store.search_skills(query)
    assert results[0]["id"] == "crypto"
    assert results[0]["score"] > 0
    assert results[0]["matched_terms"]
    assert results[0]["match_reason"].startswith("Lexical match:")


def test_sources_point_to_real_resource_section_and_lines(knowledge) -> None:
    store, library = knowledge
    source = store.search_skills("shared_prime_probe")[0]["source"]
    path = library / source["file"]
    lines = path.read_text(encoding="utf-8").splitlines()
    assert source["file"] == "skills/crypto/references/checklist.md"
    assert source["section"] == "RSA checks"
    assert source["excerpt"] == "\n".join(lines[source["start_line"] - 1:source["end_line"]])
    assert source["sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()


def test_multiple_terms_are_or_matched_and_categories_filter(knowledge) -> None:
    store, _ = knowledge
    assert store.search_skills("RSA nonexistingterm", category="crypto")[0]["id"] == "crypto"
    assert store.search_skills("RSA", category="web") == []
    assert len(store.search_skills("RSA HTTP", limit=1)) == 1
    assert {result["id"] for result in store.search_skills("RSA HTTP")} == {"crypto", "web"}


def test_search_returns_only_summaries_and_case_status_is_explicit(knowledge) -> None:
    store, _ = knowledge
    result = store.search_cases("已知因子 RSA")[0]
    assert result["case_kind"] == "method_example"
    assert result["status"] == "unverified"
    assert "solution_steps" not in result
    full = store.read_case(result["id"])
    assert full["verification"]["status"] == "unverified"
    assert full["solution_steps"]
    assert full["source"]["origin"]["path"] == "prompts/skills/crypto.md"


def test_progressive_loading_of_skill_and_whitelisted_resource(knowledge) -> None:
    store, library = knowledge
    skill = store.load_skill("crypto")
    assert "# Workflow" in skill["body"]
    assert "shared_prime_probe" not in skill["body"]
    assert skill["resources"] == ["references/checklist.md"]
    resource = store.load_skill("crypto", resource=skill["resources"][0])
    assert "shared_prime_probe" in resource["content"]
    assert resource["source"]["sha256"] == hashlib.sha256((library / resource["source"]["file"]).read_bytes()).hexdigest()
    assert "body" not in resource


def test_content_fingerprint_refreshes_without_mtime_or_size_change(knowledge) -> None:
    store, library = knowledge
    resource = library / "skills" / "crypto" / "references" / "checklist.md"
    before = resource.stat()
    assert store.search_skills("shared")
    resource.write_text(resource.read_text(encoding="utf-8").replace("shared_prime_probe", "unique_token_probe"), encoding="utf-8")
    os.utime(resource, ns=(before.st_atime_ns, before.st_mtime_ns))
    assert resource.stat().st_size == before.st_size
    assert store.search_skills("shared") == []
    assert store.search_skills("unique_token_probe")[0]["id"] == "crypto"


def test_reopening_reuses_index_and_deletion_removes_documents(knowledge) -> None:
    store, library = knowledge
    before = store.index_path.read_bytes()
    reopened = KnowledgeStore(store.index_path, library)
    assert reopened.index_path.read_bytes() == before
    (library / "cases" / "rsa-method.yml").unlink()
    assert reopened.search_cases("RSA") == []
    assert reopened.search_skills("RSA")


@pytest.mark.parametrize("query", ["", "   ", "!!!", "💡"])
def test_empty_or_nonlexical_query_returns_no_results(knowledge, query: str) -> None:
    store, _ = knowledge
    assert store.search_skills(query) == []
    assert store.search_cases(query) == []


def test_query_syntax_cannot_execute_sql_or_fts_operators(knowledge) -> None:
    store, _ = knowledge
    assert store.search_skills('RSA"; DROP TABLE documents; --')[0]["id"] == "crypto"
    assert len(store.catalog()) == 2
    assert store.search_skills("NOT (((( NEAR( * ") == []


@pytest.mark.parametrize("kwargs", [{"query": "a" * 513}, {"query": None},
                                  {"query": "RSA", "limit": 0}, {"query": "RSA", "limit": True},
                                  {"query": "RSA", "limit": 21}, {"query": "RSA", "category": "a" * 81}])
def test_search_inputs_are_bounded(knowledge, kwargs: dict) -> None:
    store, _ = knowledge
    with pytest.raises(ValueError):
        store.search_skills(**kwargs)


@pytest.mark.parametrize("identifier", ["../crypto", "/etc/passwd", "", "crypto/../../x", "A", "a" * 97])
def test_ids_cannot_be_used_as_paths(knowledge, identifier: str) -> None:
    store, _ = knowledge
    with pytest.raises(ValueError, match="Invalid"):
        store.load_skill(identifier)
    with pytest.raises(ValueError, match="Invalid"):
        store.read_case(identifier)


def test_unknown_ids_have_clear_errors(knowledge) -> None:
    store, _ = knowledge
    with pytest.raises(KeyError, match="Unknown skill ID"):
        store.load_skill("absent")
    with pytest.raises(KeyError, match="Unknown case ID"):
        store.read_case("absent")


@pytest.mark.parametrize("resource", ["../SKILL.md", "/etc/passwd", "references/../../x", "references\\x", "./SKILL.md", "SKILL.md"])
def test_resource_paths_and_whitelist_are_enforced(knowledge, resource: str) -> None:
    store, _ = knowledge
    with pytest.raises(ValueError):
        store.load_skill("crypto", resource)


def test_nested_skill_filename_is_a_resource_not_another_skill(knowledge) -> None:
    store, library = knowledge
    skill = library / "skills" / "crypto" / "SKILL.md"
    skill.write_text(skill.read_text(encoding="utf-8").replace("references/checklist.md", "references/SKILL.md"), encoding="utf-8")
    resource = skill.parent / "references" / "checklist.md"
    resource.rename(resource.with_name("SKILL.md"))
    assert len(store.catalog()) == 2
    assert "shared_prime_probe" in store.load_skill("crypto", "references/SKILL.md")["content"]


def test_symlinked_resource_cannot_read_outside_library(knowledge, tmp_path: Path) -> None:
    store, library = knowledge
    outside = tmp_path / "outside.txt"
    outside.write_text("must not be read", encoding="utf-8")
    resource = library / "skills" / "crypto" / "references" / "checklist.md"
    resource.unlink()
    resource.symlink_to(outside)
    with pytest.raises(ValueError, match="symlink"):
        store.load_skill("crypto", "references/checklist.md")


def test_invalid_replacement_does_not_destroy_existing_index(knowledge) -> None:
    store, library = knowledge
    write_case(library, status="verified")
    with pytest.raises(ValueError, match="must remain unverified"):
        store.search_cases("RSA")
    with sqlite3.connect(store.index_path) as connection:
        assert connection.execute("SELECT COUNT(*) FROM documents").fetchone()[0] == 3


def test_method_example_cannot_claim_verified_evidence(knowledge) -> None:
    store, library = knowledge
    write_case(library, verification={"status": "verified"})
    with pytest.raises(ValueError, match="cannot claim verified"):
        store.read_case("rsa-method")


def test_tokenization_keeps_code_identifiers_and_normalizes_full_width_text() -> None:
    tokens = tokenize("ＲＳＡ read_file readFile 共享素数")
    assert {"rsa", "read_file", "readfile", "read", "file", "共享", "享素", "素数"} <= set(tokens)


def test_standard_skill_metadata_json_strings_are_decoded(knowledge) -> None:
    store, library = knowledge
    write_skill(library, metadata={"category": "crypto", "keywords": '["RSA", "密码学"]',
                                  "resources": '["references/checklist.md"]',
                                  "source": json.dumps({"path": "original.md", "section": "Methods"})})
    skill = store.load_skill("crypto")
    assert skill["resources"] == ["references/checklist.md"]
    assert skill["source"]["origin"]["path"] == "original.md"
    assert store.search_skills("密码学")[0]["id"] == "crypto"


@pytest.mark.parametrize("query,skill_id,case_id", [
    ("RSA FactorDB", "rsa-factorization", "rsa-known-factor-decryption"),
    ("delta integral", "reduced-aes-integral", "reduced-aes-delta-set"),
    ("ACK transcript", "protocol-transcript", "async-protocol-transcript"),
])
def test_packaged_methods_are_searchable_and_loadable(tmp_path: Path, query: str, skill_id: str, case_id: str) -> None:
    store = KnowledgeStore(tmp_path / "knowledge.sqlite")
    assert store.search_skills(query)[0]["id"] == skill_id
    assert store.search_cases(query)[0]["id"] == case_id
    skill = store.load_skill(skill_id)
    assert store.load_skill(skill_id, skill["resources"][0])["content"]
    case = store.read_case(case_id)
    assert case["case_kind"] == "method_example"
    assert case["status"] == "unverified"
    assert skill_id in case["skill_ids"]
