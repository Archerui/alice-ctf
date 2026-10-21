from pathlib import Path

from ai_ctfer.notebook import Notebook
from ai_ctfer.schema import Category, Challenge


def test_notebook_preserves_old_target_and_appends_change_notice(tmp_path: Path) -> None:
    note = tmp_path / "ai-ctfer-notes.md"
    note.write_text(
        "# ai-ctfer notes\n\n"
        '<!-- ai-ctfer-current-targets: ["old-env.example"] -->\n\n'
        "Tried http://old-env.example/ and old-env.example/login.\n",
        encoding="utf-8",
    )

    Notebook.load(
        tmp_path,
        Challenge(
            name="sync",
            category=Category.WEB,
            description="New remote: https://new-env.example/",
        ),
        "en",
    )

    content = note.read_text(encoding="utf-8")
    assert "Tried http://old-env.example/ and old-env.example/login." in content
    assert "new-env.example" in content
    assert "Target change" in content
    assert "must be revalidated" in content


def test_notebook_records_command_result(tmp_path: Path) -> None:
    notebook = Notebook.load(
        tmp_path,
        Challenge(name="notes", description="target.example"),
        "en",
    )

    notebook.start_run("unit")

    content = (tmp_path / "ai-ctfer-notes.md").read_text(encoding="utf-8")
    assert "Run unit" in content
    assert "target.example" in content


def test_notebook_prompt_prefers_recent_tail_when_large(tmp_path: Path) -> None:
    note = tmp_path / "ai-ctfer-notes.md"
    note.write_text(
        "# ai-ctfer notes\n\n"
        '<!-- ai-ctfer-current-targets: ["target.example"] -->\n\n'
        + ("old source-reading loop\n" * 1000)
        + "recent useful conclusion: write solve.py now\n",
        encoding="utf-8",
    )
    notebook = Notebook.load(
        tmp_path,
        Challenge(name="notes", description="target.example"),
        "en",
    )

    prompt = notebook.prompt_text()

    assert "older notebook content omitted" in prompt.lower()
    assert "recent useful conclusion" in prompt
    assert len(prompt) <= 8200


def test_notebook_structured_memory_is_replaceable_view_with_evidence(tmp_path: Path) -> None:
    from ai_ctfer.memory import MemoryManager

    notebook = Notebook.load(tmp_path, Challenge(name="notes"), "en")
    notebook.start_run("run-a")
    memory = MemoryManager(challenge_id="c", run_id="run-a", environment_id="e", known_calls=["probe"])
    item = memory.record(call_id="record", kind="hypothesis", text="Maybe RSA", evidence=[{"call_id": "probe"}])
    notebook.sync_memory(memory.items)
    memory.revise(item.id, call_id="revise", reason="Probe disproved this", status="rejected")
    notebook.sync_memory(memory.items)
    content = notebook.path.read_text()
    assert content.count("<!-- ai-ctfer-structured-memory:start -->") == 1
    assert "hypothesis / rejected" in content
    assert "Earlier revisions" in content
    assert '"call_id": "probe"' in content
    assert "Run run-a" in content
