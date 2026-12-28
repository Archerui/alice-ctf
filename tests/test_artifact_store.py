import hashlib
import json
from pathlib import Path

import pytest

from alice_ctf.artifact_store import ArtifactIntegrityError, ArtifactStore


def test_round_trip_preserves_complete_utf8_output(tmp_path: Path) -> None:
    store = ArtifactStore(tmp_path / "run")
    text = "关键证据\n" + "abcdef" * 3000
    ref = store.put_text(text, source_call_id="call-1", kind="stdout")

    assert ref.path.startswith("artifacts/")
    assert ref.size_bytes == len(text.encode("utf-8"))
    assert ref.sha256 == hashlib.sha256(text.encode("utf-8")).hexdigest()
    assert ref.source_call_id == "call-1"
    assert ref.kind == "stdout"
    assert store.read_text(ref.artifact_id, limit=len(text))["text"] == text
    assert store.read_text(ref.artifact_id, limit=len(text))["truncated"] is False
    assert len(store.read_text(ref.artifact_id)["text"]) == 10000
    assert store.read_text(ref.artifact_id)["truncated"] is True


def test_offsets_and_limits_count_characters(tmp_path: Path) -> None:
    store = ArtifactStore(tmp_path / "run")
    ref = store.put_text("零一二三四五", source_call_id="call-2", kind="observation")

    fragment = store.read_text(ref.artifact_id, offset=2, limit=3)
    assert fragment["text"] == "二三四"
    assert fragment["offset"] == 2
    assert fragment["total_chars"] == 6
    assert fragment["truncated"] is True
    assert fragment["has_more"] is True
    assert store.read_text(ref.artifact_id, offset=5)["has_more"] is False
    assert store.read_text(ref.artifact_id, offset=100)["text"] == ""


def test_manifest_can_be_reopened_and_extended(tmp_path: Path) -> None:
    run_dir = tmp_path / "run"
    first = ArtifactStore(run_dir).put_text("first", source_call_id="call-1", kind="stdout")
    reopened = ArtifactStore(run_dir)
    assert reopened.get(first.artifact_id) == first
    assert reopened.read_text(first.artifact_id)["text"] == "first"
    second = reopened.put_text("second", source_call_id="call-2", kind="stderr")
    assert ArtifactStore(run_dir).get(first.artifact_id) == first
    assert ArtifactStore(run_dir).get(second.artifact_id) == second


def test_empty_output_is_a_valid_artifact(tmp_path: Path) -> None:
    store = ArtifactStore(tmp_path / "run")
    ref = store.put_text("", source_call_id="call-1", kind="stdout")
    assert ref.size_bytes == 0
    assert store.read_text(ref.artifact_id)["truncated"] is False


def test_tampering_is_detected_even_if_size_does_not_change(tmp_path: Path) -> None:
    store = ArtifactStore(tmp_path / "run")
    ref = store.put_text("original", source_call_id="call-1", kind="stdout")
    (store.run_dir / ref.path).write_text("modified", encoding="utf-8")

    with pytest.raises(ArtifactIntegrityError, match="SHA-256"):
        store.read_text(ref.artifact_id)


@pytest.mark.parametrize("artifact_id", ["../work/solve.py", "/etc/passwd", "artifacts/abc.txt", "", "a" * 32 + "/.."])
def test_invalid_ids_cannot_be_used_as_paths(tmp_path: Path, artifact_id: str) -> None:
    store = ArtifactStore(tmp_path / "run")
    with pytest.raises(ValueError, match="Invalid artifact ID"):
        store.read_text(artifact_id)


def test_unknown_id_is_reported(tmp_path: Path) -> None:
    with pytest.raises(KeyError, match="Unknown artifact ID"):
        ArtifactStore(tmp_path / "run").get("0" * 32)


@pytest.mark.parametrize("arguments", [{"offset": -1}, {"limit": -1}, {"offset": 1.5}, {"limit": True}])
def test_invalid_slice_is_rejected(tmp_path: Path, arguments: dict) -> None:
    store = ArtifactStore(tmp_path / "run")
    ref = store.put_text("text", source_call_id="call-1", kind="stdout")
    with pytest.raises(ValueError, match="non-negative integer"):
        store.read_text(ref.artifact_id, **arguments)


def test_artifact_directory_symlink_cannot_redirect_writes(tmp_path: Path) -> None:
    run_dir = tmp_path / "run"
    store = ArtifactStore(run_dir)
    outside = tmp_path / "outside"
    outside.mkdir()
    store.artifacts_dir.rmdir()
    store.artifacts_dir.symlink_to(outside, target_is_directory=True)

    with pytest.raises(ArtifactIntegrityError, match="symlink"):
        store.put_text("must not escape", source_call_id="call-1", kind="stdout")
    assert list(outside.iterdir()) == []


def test_symlinked_parent_cannot_redirect_initialization(tmp_path: Path) -> None:
    outside = tmp_path / "outside"
    outside.mkdir()
    alias = tmp_path / "alias"
    alias.symlink_to(outside, target_is_directory=True)
    with pytest.raises(ArtifactIntegrityError, match="symlink"):
        ArtifactStore(alias / "run")
    assert list(outside.iterdir()) == []


def test_artifact_file_symlink_cannot_redirect_reads(tmp_path: Path) -> None:
    store = ArtifactStore(tmp_path / "run")
    ref = store.put_text("original", source_call_id="call-1", kind="stdout")
    outside = tmp_path / "outside.txt"
    outside.write_text("original", encoding="utf-8")
    artifact_path = store.run_dir / ref.path
    artifact_path.unlink()
    artifact_path.symlink_to(outside)

    with pytest.raises(ArtifactIntegrityError, match="safely read"):
        store.read_text(ref.artifact_id)


def test_manifest_symlink_cannot_redirect_reads_or_writes(tmp_path: Path) -> None:
    store = ArtifactStore(tmp_path / "run")
    outside = tmp_path / "outside.json"
    original = '{"version": 1, "artifacts": []}'
    outside.write_text(original, encoding="utf-8")
    (store.artifacts_dir / "manifest.json").symlink_to(outside)

    with pytest.raises(ArtifactIntegrityError, match="safely read"):
        store.put_text("unsafe", source_call_id="call-1", kind="stdout")
    assert outside.read_text(encoding="utf-8") == original


def test_manifest_path_tampering_is_rejected(tmp_path: Path) -> None:
    store = ArtifactStore(tmp_path / "run")
    ref = store.put_text("text", source_call_id="call-1", kind="stdout")
    manifest_path = store.artifacts_dir / "manifest.json"
    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    payload["artifacts"][0]["path"] = "../outside.txt"
    manifest_path.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(ArtifactIntegrityError, match="Invalid artifact manifest"):
        store.read_text(ref.artifact_id)
