from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from types import SimpleNamespace

import pytest

from alice_ctf.artifact_store import ArtifactStore
from alice_ctf.artifacts import write_success_artifacts
from alice_ctf.schema import Challenge
from alice_ctf.team_artifacts import publish_team_success
from alice_ctf.team_protocol import (
    EvidenceRef,
    TeamArtifactRef,
    VerificationCheck,
    VerificationResult,
    WorkerResult,
)


@pytest.fixture
def team(tmp_path: Path):
    parent = tmp_path / ".alice" / "runs" / "team"
    worker = parent / "tasks" / "solve-local" / "run"
    verifier = parent / "tasks" / "verify-local" / "run"
    for run_dir in (parent, worker, verifier):
        (run_dir / "work").mkdir(parents=True)
    flag = "flag{checked}"
    observation = ArtifactStore(worker).put_text(flag, source_call_id="solve-call", kind="stdout")
    checked = ArtifactStore(verifier).put_text("check passed: " + flag, source_call_id="verify-call", kind="stdout")
    worker_ref = EvidenceRef(run_id="solver-run", call_id="solve-call", artifact_id=observation.artifact_id, quote=flag)
    verifier_ref = EvidenceRef(run_id="verifier-run", call_id="verify-call", artifact_id=checked.artifact_id, quote="check passed")
    report = WorkerResult(
        task_id="solve-local", run_id="solver-run", status="completed", summary="Derived the candidate.",
        evidence=[worker_ref], candidate_flags=[flag],
        artifacts=[TeamArtifactRef(task_id="solve-local", run_id="solver-run", artifact=observation)],
    )
    verification = VerificationResult(
        task_id="verify-local", run_id="verifier-run", verdict="supported", summary="The local checker accepted this candidate.",
        checks=[VerificationCheck(method="Run the challenge's local checker.", call_id="verify-call", result="supported", evidence=[verifier_ref])],
        evidence=[verifier_ref], candidate_flags=[flag],
    )
    return SimpleNamespace(
        root=tmp_path, parent=parent, worker=worker, verifier=verifier,
        flag=flag, report=report, verification=verification,
        observation=observation, checked=checked,
    )


def publish(team):
    return publish_team_success(team.parent, team.worker, team.verifier, team.report, team.verification, team.flag)


def test_team_publication_copies_selected_scripts_and_retains_provenance(team) -> None:
    script = b"print('flag{checked}')\n"
    (team.worker / "work" / "solve.py").write_bytes(script)
    (team.worker / "work" / "helper.py").write_text("VALUE = 1\n", encoding="utf-8")
    (team.worker / "work" / "private.txt").write_text("not an export\n", encoding="utf-8")
    (team.verifier / "work" / "solve.py").write_text("wrong script\n", encoding="utf-8")

    result = publish(team)

    assert (team.parent / "work" / "solve.py").read_bytes() == script
    assert (team.parent / "work" / "helper.py").exists()
    assert not (team.parent / "work" / "private.txt").exists()
    assert result["worker_result"]["run_id"] == "solver-run"
    assert result["verification"]["run_id"] == "verifier-run"
    copied = next(item for item in result["scripts"] if item["name"] == "solve.py")
    assert copied["source_path"] == "tasks/solve-local/run/work/solve.py"
    assert copied["source_task_id"] == "solve-local"
    assert copied["sha256"] == hashlib.sha256(script).hexdigest()
    assert {item["artifact"]["artifact_id"] for item in result["evidence_artifacts"]} == {
        team.observation.artifact_id, team.checked.artifact_id,
    }
    assert json.loads((team.parent / "team_success.json").read_text()) == result
    assert not (team.parent / "trace.jsonl").exists(), "Publication must not fabricate tool execution events"


def test_team_publication_is_idempotent_and_repairs_a_missing_copy(team) -> None:
    (team.worker / "work" / "solve.py").write_text("print(1)\n", encoding="utf-8")
    first = publish(team)
    record = team.parent / "team_success.json"
    script = team.parent / "work" / "solve.py"
    before = record.stat().st_mtime_ns, script.stat().st_mtime_ns

    assert publish(team) == first
    assert (record.stat().st_mtime_ns, script.stat().st_mtime_ns) == before
    script.unlink()
    assert publish(team) == first
    assert script.read_text() == "print(1)\n"


@pytest.mark.parametrize("location", ["source", "published"])
def test_team_publication_refuses_changed_script_after_publication(team, location) -> None:
    (team.worker / "work" / "solve.py").write_text("print(1)\n", encoding="utf-8")
    publish(team)
    run = team.worker if location == "source" else team.parent
    (run / "work" / "solve.py").write_text("edited by user\n", encoding="utf-8")

    with pytest.raises(ValueError, match="differs|changed"):
        publish(team)
    assert (run / "work" / "solve.py").read_text() == "edited by user\n"


@pytest.mark.parametrize("location", ["source", "destination", "source_workspace", "destination_workspace"])
def test_team_publication_rejects_symlinks(team, location) -> None:
    safe = team.root / "safe.py"
    safe.write_text("print(1)\n", encoding="utf-8")
    if location == "source":
        (team.worker / "work" / "solve.py").symlink_to(safe)
    elif location == "destination":
        (team.worker / "work" / "solve.py").write_text("print(1)\n", encoding="utf-8")
        (team.parent / "work" / "solve.py").symlink_to(safe)
    else:
        workspace = (team.worker if location == "source_workspace" else team.parent) / "work"
        workspace.rmdir()
        workspace.symlink_to(team.root, target_is_directory=True)

    with pytest.raises(ValueError, match="symlink"):
        publish(team)
    assert safe.read_text() == "print(1)\n"
    assert not (team.parent / "team_success.json").exists()


def test_team_publication_rejects_fifo_without_blocking(team) -> None:
    os.mkfifo(team.worker / "work" / "solve.py")

    with pytest.raises(ValueError, match="regular file"):
        publish(team)


def test_team_publication_requires_child_runs(team) -> None:
    unrelated = team.root / "unrelated"
    unrelated.mkdir()

    with pytest.raises(ValueError, match="distinct child runs"):
        publish_team_success(team.parent, unrelated, team.verifier, team.report, team.verification, team.flag)


@pytest.mark.parametrize("change", ["same_run", "uncertain", "wrong_candidate", "failed_worker"])
def test_team_publication_requires_independent_support(team, change) -> None:
    if change == "same_run":
        team.verification = team.verification.model_copy(update={"run_id": team.report.run_id})
    elif change == "uncertain":
        team.verification = team.verification.model_copy(update={"verdict": "uncertain"})
    elif change == "wrong_candidate":
        team.verification = team.verification.model_copy(update={"candidate_flags": ["flag{other}"]})
    else:
        team.report = team.report.model_copy(update={"status": "failed"})

    with pytest.raises(ValueError, match="independent"):
        publish(team)
    assert not (team.parent / "team_success.json").exists()


def test_team_publication_rechecks_evidence_hashes_before_copy(team) -> None:
    (team.worker / "work" / "solve.py").write_text("print(1)\n", encoding="utf-8")
    (team.verifier / team.checked.path).write_text("tampered evidence", encoding="utf-8")

    with pytest.raises(ValueError, match="SHA-256"):
        publish(team)
    assert not (team.parent / "work" / "solve.py").exists()
    assert not (team.parent / "team_success.json").exists()


@pytest.mark.parametrize("language", ["en", "zh"])
def test_team_writeup_contains_actual_check_and_source_ids(team, language) -> None:
    (team.worker / "work" / "solve.py").write_text("print('flag{checked}')\n", encoding="utf-8")
    publish(team)

    output = write_success_artifacts(
        challenge_dir=team.root, run_dir=team.parent,
        challenge=Challenge(name="team fixture"), flag=team.flag, language=language,
    )

    writeup = output.writeup_path.read_text()
    assert "Run the challenge's local checker." in writeup
    assert "verify-call" in writeup
    assert "solver-run" in writeup
    assert "verifier-run" in writeup
    assert team.checked.sha256 in writeup
    assert "team_success.json" in writeup
    assert "print('flag{checked}')" in output.solve_path.read_text()


def test_team_without_script_exports_an_explicit_result_only_fallback(team) -> None:
    # An unrelated original attachment must not be mistaken for the selected
    # worker's solution just because it uses a familiar script filename.
    (team.parent / "work" / "solve.py").write_text("raise RuntimeError('original attachment')\n", encoding="utf-8")
    publish(team)

    output = write_success_artifacts(
        challenge_dir=team.root, run_dir=team.parent,
        challenge=Challenge(name="team fixture"), flag=team.flag, language="en",
    )

    assert "print(FLAG)" in output.solve_path.read_text()
    assert "original attachment" not in output.solve_path.read_text()
    assert "printing it is not a reproduction" in output.writeup_path.read_text()


def test_team_export_refuses_tampered_published_script(team) -> None:
    (team.worker / "work" / "solve.py").write_text("print(1)\n", encoding="utf-8")
    publish(team)
    (team.parent / "work" / "solve.py").write_text("changed\n", encoding="utf-8")

    with pytest.raises(ValueError, match="content changed"):
        write_success_artifacts(
            challenge_dir=team.root, run_dir=team.parent,
            challenge=Challenge(name="team fixture"), flag=team.flag, language="en",
        )
