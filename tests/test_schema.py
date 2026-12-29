from pathlib import Path

import pytest

from alice_ctf.schema import Category, Challenge, LLMConfig, Remote, load_challenge
from alice_ctf import model_interface


def test_load_challenge_defaults_to_workdir_name(tmp_path: Path) -> None:
    challenge = load_challenge(tmp_path)

    assert challenge.name == tmp_path.name
    assert challenge.category == Category.UNKNOWN
    assert challenge.limits.max_steps == 100
    assert challenge.limits.command_timeout_sec == 600
    assert challenge.limits.max_output_chars == 50000
    assert challenge.model.name == model_interface.default_model_provider()
    assert challenge.model.api_model == model_interface.get_api_model(challenge.model.name)
    assert "temperature" not in challenge.model.model_dump()


def test_load_challenge_repairs_unindented_description_lines(tmp_path: Path) -> None:
    (tmp_path / "challenge.yml").write_text(
        "name: treasure\n"
        "category: web\n"
        "description: |-\n"
        " Let's go hunt down some treasure! The flag is split into 4 parts.\n"
        "\n"
        "treasure-hunt.tjc.tf\n"
        "\n"
        "limits:\n"
        "  max_steps: 7\n",
        encoding="utf-8",
    )

    challenge = load_challenge(tmp_path)

    assert challenge.name == "treasure"
    assert challenge.category == Category.WEB
    assert "Let's go hunt down some treasure!" in (challenge.description or "")
    assert "treasure-hunt.tjc.tf" in (challenge.description or "")
    assert challenge.limits.max_steps == 7


def test_invalid_flag_regex_fails() -> None:
    with pytest.raises(Exception):
        Challenge(flag_regex="[")


def test_one_line_remote_is_supported() -> None:
    remote = Remote.model_validate("nc example.com 31337")

    assert remote.raw == "nc example.com 31337"
    assert remote.configured
    assert remote.as_prompt_value() == "nc example.com 31337"


def test_prompt_dict_uses_one_line_remote() -> None:
    challenge = Challenge(remote="example.com:31337")  # type: ignore[arg-type]

    assert challenge.as_prompt_dict()["remote"] == "example.com:31337"
    assert "flag_regex" not in challenge.as_prompt_dict()


def test_model_default_matches_provider_config() -> None:
    config = LLMConfig()

    assert config.name == model_interface.default_model_provider()
    assert config.api_model == model_interface.get_api_model(config.name)
    assert config.reasoning_effort == model_interface.get_reasoning_effort(config.name)
    assert config.temperature == model_interface.get_default_temperature(config.name)


@pytest.mark.parametrize("name", ["gpt", "openai", "gpt-6.1-sol", "gpt-6.1-sol-high"])
def test_model_alias_resolves_to_gpt_61_sol_high(name) -> None:
    config = LLMConfig(name=name)

    assert config.name == "gpt"
    assert config.api_model == "gpt-6.1-sol"
    assert config.reasoning_effort == "high"


@pytest.mark.parametrize("name", ["deepseek", "deepseek-flash", "deepseek-v4-flash"])
def test_deepseek_alias_resolves_to_current_flash(name) -> None:
    config = LLMConfig(name=name)

    assert config.name == "deepseek"
    assert config.api_model == "deepseek-flash"


@pytest.mark.parametrize("name", ["gpt-5.5", "gpt-5.5-xhigh", "deepseek-v4-pro"])
def test_old_model_names_do_not_silently_select_new_models(name) -> None:
    with pytest.raises(ValueError, match="model.name must be one of"):
        LLMConfig(name=name)


def test_model_assignment_is_normalized() -> None:
    config = LLMConfig()

    config.name = "openai"

    assert config.name == "gpt"
    assert config.api_model == "gpt-6.1-sol"


def test_model_provider_can_be_added_from_model_interface(monkeypatch) -> None:
    monkeypatch.setitem(
        model_interface.MODEL_PROVIDERS,
        "xiaoma",
        {
            "aliases": ["xiaoma", "unit-xiaoma-high"],
            "api_key_env": "GPT_TEST_API_KEY",
            "base_url": "https://xiaoma.best/v1",
            "api_model": "gpt-5.5-high",
            "api_style": "chat_completions",
            "reasoning_effort": None,
        },
    )

    config = LLMConfig(name="unit-xiaoma-high")

    assert config.name == "xiaoma"
    assert config.provider == "xiaoma"
    assert config.api_model == "gpt-5.5-high"
    assert config.reasoning_effort is None
