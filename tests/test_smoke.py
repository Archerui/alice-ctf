from pathlib import Path

from alice_ctf.model_interface import default_model_provider
from alice_ctf.schema import Category, load_challenge
from alice_ctf.smoke import SMOKE_HEX, write_smoke_challenge


def test_write_smoke_challenge(tmp_path: Path) -> None:
    write_smoke_challenge(tmp_path)

    assert (tmp_path / "message.hex").read_text(encoding="utf-8").strip() == SMOKE_HEX
    challenge = load_challenge(tmp_path)
    assert challenge.name == "deepseek-smoke"
    assert challenge.category == Category.CRYPTO
    assert challenge.description == "The file message.hex contains a hex-encoded flag. Decode it."
    assert not challenge.remote.configured
    assert "example.com" not in (tmp_path / "challenge.yml").read_text(encoding="utf-8")
    assert challenge.limits.max_steps == 5
    assert challenge.limits.command_timeout_sec == 600
    assert challenge.limits.max_output_chars == 50000
    assert challenge.model.name == default_model_provider()
