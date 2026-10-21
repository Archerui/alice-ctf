"""Local, source-addressable retrieval for packaged skills and method cases.

The SQLite file is a disposable per-run index. Markdown/YAML remain the source
of truth; changing their bytes invalidates the index. This module never calls a
model or imports successful runs into the curated library.
"""

from __future__ import annotations

import hashlib
import json
import re
import sqlite3
import unicodedata
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path, PurePosixPath
from typing import Any

import yaml


_INDEX_VERSION = "1"
_ID = re.compile(r"[a-z0-9][a-z0-9_-]{0,95}\Z")
_PARTS = re.compile(r"[a-zA-Z0-9_]+|[\u3400-\u4dbf\u4e00-\u9fff]+")
_CJK = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff]+\Z")
_MAX_FILE_BYTES = 1024 * 1024
_MAX_QUERY_CHARS = 512


def tokenize(text: str) -> list[str]:
    """Normalize English/code identifiers and Chinese bigrams for FTS5.

    This is deterministic lexical retrieval, without embeddings or an online
    language segmenter. Curated bilingual keywords bridge translated terms.
    """
    normalized = unicodedata.normalize("NFKC", text)
    tokens: list[str] = []
    for part in _PARTS.findall(normalized):
        if _CJK.fullmatch(part):
            tokens.extend([part] if len(part) == 1 else [part[i:i + 2] for i in range(len(part) - 1)])
            continue
        tokens.append(part.casefold())
        # Retain the complete identifier and its components (read_file/readFile).
        split = re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", part)
        tokens.extend(piece.casefold() for piece in split.split("_") if piece and piece != part)
    return tokens


def _identifier(value: str, label: str) -> str:
    if not isinstance(value, str) or not _ID.fullmatch(value):
        raise ValueError(f"Invalid {label}: use a lowercase knowledge ID, not a file path")
    return value


def _mapping(value: Any, label: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ValueError(f"{label} must be a mapping")
    return value


def _required_text(data: dict[str, Any], field: str) -> str:
    value = data.get(field)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"Knowledge field {field!r} must be non-empty text")
    return value


def _skill_metadata(value: Any) -> dict[str, Any]:
    """Agent Skills metadata values are strings; decode our structured fields."""
    metadata = dict(_mapping(value, "Skill metadata"))
    for field in ("keywords", "source", "resources"):
        if isinstance(metadata.get(field), str):
            try:
                metadata[field] = json.loads(metadata[field])
            except json.JSONDecodeError as exc:
                raise ValueError(f"Skill metadata.{field} must contain valid JSON") from exc
    return metadata


def _sections(text: str, *, first_line: int = 1) -> list[dict[str, Any]]:
    """Keep line addresses, splitting long sections into small evidence windows."""
    lines = text.splitlines()
    sections: list[dict[str, Any]] = []
    section = "Overview"
    start = first_line
    block: list[str] = []

    def flush() -> None:
        if block and any(line.strip() for line in block):
            sections.append({"section": section, "start_line": start,
                             "end_line": start + len(block) - 1, "text": "\n".join(block)})

    for offset, line in enumerate(lines):
        heading = re.match(r"^#{1,6}\s+(.+?)\s*#*\s*$", line)
        label = re.match(r"^([^\s#-].{0,100}):\s*$", line)
        new_section = heading.group(1) if heading else label.group(1) if label else None
        if new_section and block:
            flush()
            block = []
            start = first_line + offset
        if new_section:
            section = new_section
        if block and sum(len(item) + 1 for item in block) + len(line) > 2400:
            flush()
            block = []
            start = first_line + offset
        block.append(line)
    flush()
    return sections


class KnowledgeStore:
    """Search packaged knowledge with a SQLite index belonging to one run."""

    def __init__(self, index_path: Path, library_dir: Path | None = None) -> None:
        self.index_path = Path(index_path)
        self.library_dir = (Path(library_dir) if library_dir is not None
                            else Path(__file__).with_name("knowledge")).absolute()
        # Constructing a resumed loop must not write before its run lock, or
        # require current library files when returning an already-finished run.

    def _read(self, path: Path) -> str:
        try:
            relative = path.relative_to(self.library_dir)
        except ValueError as exc:
            raise ValueError("Knowledge resource is outside the library") from exc
        current = self.library_dir
        for part in relative.parts:
            current = current / part
            if current.is_symlink():
                raise ValueError("Knowledge resources cannot contain symlinks")
        if not path.is_file():
            raise ValueError(f"Knowledge resource is not a regular file: {relative}")
        if path.stat().st_size > _MAX_FILE_BYTES:
            raise ValueError(f"Knowledge resource exceeds {_MAX_FILE_BYTES} bytes: {relative}")
        return path.read_bytes().decode("utf-8")

    def _files(self) -> list[tuple[str, str]]:
        paths = sorted(set(self.library_dir.glob("skills/*/SKILL.md"))
                       | set(self.library_dir.glob("cases/*.yml"))
                       | set(self.library_dir.glob("cases/*.yaml")))
        files = {path.relative_to(self.library_dir).as_posix(): self._read(path) for path in paths}
        for filename, text in list(files.items()):
            if not filename.startswith("skills/"):
                continue
            lines = text.splitlines()
            if not lines or lines[0].strip() != "---":
                raise ValueError(f"Skill {filename} requires YAML frontmatter")
            try:
                end = next(i for i, line in enumerate(lines[1:], 1) if line.strip() == "---")
            except StopIteration as exc:
                raise ValueError(f"Skill {filename} has unclosed frontmatter") from exc
            data = _mapping(yaml.safe_load("\n".join(lines[1:end])), "Skill frontmatter")
            metadata = _skill_metadata(data.get("metadata", {}))
            resources = metadata.get("resources", [])
            if not isinstance(resources, list) or any(not isinstance(item, str) for item in resources):
                raise ValueError("Skill metadata.resources must be a list of relative paths")
            identifier = _identifier(_required_text(data, "name"), "skill ID")
            for resource in resources:
                path = self._resource_path(identifier, resource)
                files[path.relative_to(self.library_dir).as_posix()] = self._read(path)
        return sorted(files.items())

    def _parse(self, filename: str, text: str) -> dict[str, Any]:
        if filename.startswith("skills/"):
            lines = text.splitlines()
            if not lines or lines[0].strip() != "---":
                raise ValueError(f"Skill {filename} requires YAML frontmatter")
            try:
                end = next(i for i, line in enumerate(lines[1:], 1) if line.strip() == "---")
            except StopIteration as exc:
                raise ValueError(f"Skill {filename} has unclosed frontmatter") from exc
            data = _mapping(yaml.safe_load("\n".join(lines[1:end])), "Skill frontmatter")
            identifier = _identifier(_required_text(data, "name"), "skill ID")
            if identifier != PurePosixPath(filename).parent.name:
                raise ValueError("Skill name must match its directory")
            metadata = _skill_metadata(data.get("metadata", {}))
            description = _required_text(data, "description")
            category = metadata.get("category", "unknown")
            keywords = metadata.get("keywords", [])
            resources = metadata.get("resources", [])
            if not isinstance(resources, list) or any(not isinstance(item, str) for item in resources):
                raise ValueError("Skill metadata.resources must be a list of relative paths")
            for resource in resources:
                self._resource_path(identifier, resource)
            body = "\n".join(lines[end + 1:]).strip()
            payload = {"id": identifier, "kind": "skill", "name": identifier,
                       "title": data.get("title", identifier), "description": description,
                       "summary": description, "category": category, "metadata": metadata,
                       "resources": resources, "body": body, "version": metadata.get("version", 1),
                       "source": {"file": filename, "section": "Skill", "start_line": 1,
                                  "end_line": len(lines), "origin": metadata.get("source"),
                                  "sha256": hashlib.sha256(text.encode()).hexdigest()}}
            sections = _sections("\n".join(lines[end + 1:]), first_line=end + 2)
            for resource in resources:
                path = self._resource_path(identifier, resource)
                resource_text = self._read(path)
                resource_hash = hashlib.sha256(resource_text.encode()).hexdigest()
                sections.extend({**section, "file": path.relative_to(self.library_dir).as_posix(),
                                 "sha256": resource_hash} for section in _sections(resource_text))
        else:
            data = _mapping(yaml.safe_load(text), "Case")
            identifier = _identifier(_required_text(data, "id"), "case ID")
            if identifier != PurePosixPath(filename).stem:
                raise ValueError("Case ID must match its filename")
            title = _required_text(data, "title")
            summary = _required_text(data, "summary")
            kind = _required_text(data, "kind")
            status = _required_text(data, "status")
            if kind == "method_example" and status != "unverified":
                raise ValueError("Method examples must remain unverified")
            verification = _mapping(data.get("verification", {}), "Case verification")
            if kind == "method_example" and verification.get("status", "unverified") != "unverified":
                raise ValueError("Method examples cannot claim verified evidence")
            category = data.get("category", "unknown")
            keywords = data.get("keywords", [])
            payload = {**data, "case_kind": kind, "kind": "case", "name": identifier,
                       "description": summary, "version": data.get("version", 1), "source": {"file": filename,
                           "section": "Case", "start_line": 1, "end_line": len(text.splitlines()),
                           "origin": data.get("source"), "sha256": hashlib.sha256(text.encode()).hexdigest()}}
            sections = _sections(text)
        if not isinstance(category, str) or len(category) > 80:
            raise ValueError("Knowledge category must be text of at most 80 characters")
        if not isinstance(keywords, list) or any(not isinstance(item, str) for item in keywords):
            raise ValueError("Knowledge keywords must be a list of strings")
        payload["category"] = category
        return {"id": identifier, "kind": payload["kind"], "category": category,
                "title": str(payload["title"]), "summary": str(payload["summary"]),
                "keywords": keywords, "payload": payload, "sections": sections,
                "file": filename}

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        connection = sqlite3.connect(self.index_path, timeout=15)
        connection.row_factory = sqlite3.Row
        try:
            with connection:
                yield connection
        finally:
            connection.close()

    def _ensure_index(self) -> None:
        if self.library_dir.is_symlink():
            raise ValueError("Knowledge library cannot be a symlink")
        self.library_dir = self.library_dir.resolve()
        if not self.library_dir.is_dir():
            raise ValueError("Knowledge library directory does not exist")
        self.index_path.parent.mkdir(parents=True, exist_ok=True)
        if self.index_path.is_symlink():
            raise ValueError("Knowledge index cannot be a symlink")
        files = self._files()
        fingerprint = hashlib.sha256(json.dumps([_INDEX_VERSION, files], ensure_ascii=False).encode()).hexdigest()
        with self._connect() as connection:
            connection.execute("CREATE TABLE IF NOT EXISTS metadata (key TEXT PRIMARY KEY, value TEXT NOT NULL)")
            row = connection.execute("SELECT value FROM metadata WHERE key='fingerprint'").fetchone()
            if row is not None and row["value"] == fingerprint:
                return
            # Parse before replacing anything, preserving a usable old index on malformed input.
            documents = [self._parse(filename, text) for filename, text in files
                         if filename.startswith("cases/")
                         or (len(PurePosixPath(filename).parts) == 3 and filename.endswith("/SKILL.md"))]
            connection.execute("BEGIN IMMEDIATE")
            connection.execute("DROP TABLE IF EXISTS documents")
            connection.execute("DROP TABLE IF EXISTS chunks")
            connection.execute("DROP TABLE IF EXISTS chunks_fts")
            connection.execute("CREATE TABLE documents (kind TEXT, id TEXT, category TEXT, payload TEXT, PRIMARY KEY (kind,id))")
            connection.execute("CREATE TABLE chunks (kind TEXT, id TEXT, source TEXT, text TEXT)")
            connection.execute("CREATE VIRTUAL TABLE chunks_fts USING fts5(tokens, title_tokens, keyword_tokens)")
            for document in documents:
                payload = document["payload"]
                connection.execute("INSERT INTO documents VALUES (?,?,?,?)", (
                    document["kind"], document["id"], document["category"],
                    json.dumps(payload, ensure_ascii=False)))
                sections = document["sections"] or [{"section": "Overview", "start_line": 1,
                                                       "end_line": 1, "text": document["summary"]}]
                for section in sections:
                    source = {key: value for key, value in section.items() if key != "text"}
                    source.setdefault("file", document["file"])
                    source.setdefault("sha256", payload["source"]["sha256"])
                    source["origin"] = payload["source"].get("origin")
                    cursor = connection.execute("INSERT INTO chunks VALUES (?,?,?,?)", (
                        document["kind"], document["id"], json.dumps(source, ensure_ascii=False), section["text"]))
                    connection.execute("INSERT INTO chunks_fts(rowid,tokens,title_tokens,keyword_tokens) VALUES (?,?,?,?)", (
                        cursor.lastrowid, " ".join(tokenize(section["text"])),
                        " ".join(tokenize(document["title"] + " " + document["summary"])),
                        " ".join(tokenize(" ".join(document["keywords"])))))
            connection.execute("INSERT OR REPLACE INTO metadata VALUES ('fingerprint',?)", (fingerprint,))

    @staticmethod
    def _brief(payload: dict[str, Any]) -> dict[str, Any]:
        fields = ("id", "kind", "name", "title", "category", "description", "summary", "case_kind", "status", "version", "source")
        return {key: payload[key] for key in fields if key in payload}

    def catalog(self) -> list[dict[str, Any]]:
        """Return only skill metadata, leaving bodies/resources unloaded in context."""
        self._ensure_index()
        with self._connect() as connection:
            rows = connection.execute("SELECT payload FROM documents WHERE kind='skill' ORDER BY id").fetchall()
        return [self._brief(json.loads(row["payload"])) for row in rows]

    def _search(self, kind: str, query: str, category: str | None, limit: int) -> list[dict[str, Any]]:
        if not isinstance(query, str) or len(query) > _MAX_QUERY_CHARS:
            raise ValueError(f"Knowledge query must be text of at most {_MAX_QUERY_CHARS} characters")
        if type(limit) is not int or not 1 <= limit <= 20:
            raise ValueError("Knowledge search limit must be an integer between 1 and 20")
        if category is not None and (not isinstance(category, str) or len(category) > 80):
            raise ValueError("Knowledge category must be text of at most 80 characters")
        terms = list(dict.fromkeys(tokenize(query)))[:64]
        if not terms:
            return []
        # Only normalized quoted tokens enter MATCH; user SQL/FTS syntax is never executed.
        expression = " OR ".join('"' + term + '"' for term in terms)
        self._ensure_index()
        sql = ("SELECT d.payload,c.source,c.text,bm25(chunks_fts,1.0,4.0,2.0) AS rank "
               "FROM chunks_fts JOIN chunks c ON c.rowid=chunks_fts.rowid "
               "JOIN documents d ON d.kind=c.kind AND d.id=c.id "
               "WHERE chunks_fts MATCH ? AND d.kind=?")
        args: list[Any] = [expression, kind]
        if category is not None:
            sql += " AND d.category=?"
            args.append(category)
        sql += " ORDER BY rank,d.id,c.rowid"
        with self._connect() as connection:
            rows = connection.execute(sql, args).fetchall()
        results: dict[str, dict[str, Any]] = {}
        for row in rows:
            payload = json.loads(row["payload"])
            identifier = payload["id"]
            source = json.loads(row["source"])
            source["excerpt"] = row["text"][:700]
            if identifier in results:
                if len(results[identifier]["matches"]) < 3:
                    results[identifier]["matches"].append(source)
                continue
            if len(results) >= limit:
                continue
            searchable = set(tokenize(row["text"] + " " + payload["title"] + " " + payload["summary"]))
            metadata = payload.get("metadata", {})
            searchable.update(tokenize(" ".join(metadata.get("keywords", payload.get("keywords", [])))))
            matched = [term for term in terms if term in searchable]
            results[identifier] = {**self._brief(payload), "source": source,
                                   "score": round(-float(row["rank"]), 8), "matched_terms": matched,
                                   "match_reason": "Lexical match: " + ", ".join(matched), "matches": [source]}
        return list(results.values())

    def search_skills(self, query: str, category: str | None = None, limit: int = 5) -> list[dict[str, Any]]:
        return self._search("skill", query, category, limit)

    def search_cases(self, query: str, category: str | None = None, limit: int = 5) -> list[dict[str, Any]]:
        return self._search("case", query, category, limit)

    def _load(self, kind: str, identifier: str) -> dict[str, Any]:
        _identifier(identifier, f"{kind} ID")
        self._ensure_index()
        with self._connect() as connection:
            row = connection.execute("SELECT payload FROM documents WHERE kind=? AND id=?", (kind, identifier)).fetchone()
        if row is None:
            raise KeyError(f"Unknown {kind} ID: {identifier}")
        return json.loads(row["payload"])

    def _resource_path(self, skill_id: str, resource: str) -> Path:
        if not isinstance(resource, str) or not resource or "\\" in resource or "\x00" in resource:
            raise ValueError("Skill resource must be a relative POSIX path")
        parts = resource.split("/")
        if resource.startswith("/") or any(part in {"", ".", ".."} for part in parts):
            raise ValueError("Skill resource must be a relative path without traversal")
        return self.library_dir / "skills" / skill_id / resource

    def load_skill(self, skill_id: str, resource: str | None = None) -> dict[str, Any]:
        payload = self._load("skill", skill_id)
        if resource is None:
            return payload
        path = self._resource_path(skill_id, resource)
        if resource not in payload["resources"]:
            raise ValueError("Skill resource is not in its declared resources whitelist")
        content = self._read(path)
        return {**self._brief(payload), "resource": resource, "content": content,
                "source": {"file": path.relative_to(self.library_dir).as_posix(),
                           "section": "Resource", "start_line": 1, "end_line": len(content.splitlines()),
                           "origin": payload["source"].get("origin"),
                           "sha256": hashlib.sha256(content.encode()).hexdigest()}}

    def read_case(self, case_id: str) -> dict[str, Any]:
        """Load the full record, including explicit case_kind and evidence status."""
        return self._load("case", case_id)
