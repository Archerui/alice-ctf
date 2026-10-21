from pathlib import Path

from ai_ctfer.files import copy_challenge_files, restore_previous_work_files


def test_copy_challenge_files_excludes_notes(tmp_path: Path) -> None:
    source = tmp_path / "src"
    dest = tmp_path / "dest"
    source.mkdir()
    (source / "challenge.yml").write_text("name: unit\n", encoding="utf-8")
    (source / "ai-ctfer-notes.md").write_text("old attempts\n", encoding="utf-8")

    copy_challenge_files(source, dest)

    assert (dest / "challenge.yml").exists()
    assert not (dest / "ai-ctfer-notes.md").exists()


def test_restore_previous_work_files_copies_wip_script(tmp_path: Path) -> None:
    challenge_dir = tmp_path / "challenge"
    old_work = challenge_dir / ".ai-ctfer" / "runs" / "20260101_000000" / "work"
    newer_work = challenge_dir / ".ai-ctfer" / "runs" / "20260101_003000" / "work"
    current_run = challenge_dir / ".ai-ctfer" / "runs" / "20260101_010000"
    current_work = current_run / "work"
    old_work.mkdir(parents=True)
    newer_work.mkdir(parents=True)
    current_work.mkdir(parents=True)
    (old_work / "solve.py").write_text("print('wip')\n", encoding="utf-8")
    (old_work / "random.log").write_text("noise\n", encoding="utf-8")
    (newer_work / "pow.py").write_text("print('pow')\n", encoding="utf-8")

    restored = restore_previous_work_files(challenge_dir, current_run, current_work)

    assert {path.name for path in restored} == {"solve.py", "pow.py"}
    assert (current_work / "solve.py").read_text(encoding="utf-8") == "print('wip')\n"
    assert (current_work / "pow.py").read_text(encoding="utf-8") == "print('pow')\n"
    assert not (current_work / "random.log").exists()
