from pathlib import Path
import runpy
from types import SimpleNamespace

import pytest
import httpx
from openai import APIConnectionError

from alice_ctf import model_interface
from alice_ctf.model_interface import ChatCall, call_chat_model, create_chat_client
from alice_ctf.schema import LLMConfig


def test_provider_registry_is_loaded_from_root_config_file() -> None:
    repo_root = Path(__file__).resolve().parents[1]

    assert (repo_root / "model_providers.py").exists()
    settings = runpy.run_path(str(repo_root / "model_providers.py"))
    assert model_interface.DEFAULT_MODEL_PROVIDER == settings["DEFAULT_MODEL_PROVIDER"]
    assert model_interface.MODEL_PROVIDERS == settings["MODEL_PROVIDERS"]
    assert "gpt" in model_interface.MODEL_PROVIDERS
    assert "deepseek" in model_interface.MODEL_PROVIDERS
    assert model_interface.MODEL_PROVIDERS["deepseek"]["api_style"] == "chat_completions"
    assert Path(model_interface._PROVIDER_SETTINGS.__file__).resolve() == repo_root / "model_providers.py"


def test_create_chat_client_uses_deepseek_base_url(monkeypatch) -> None:
    captured: dict[str, object] = {}

    class FakeOpenAI:
        def __init__(self, **kwargs) -> None:
            captured.update(kwargs)

    monkeypatch.setattr(model_interface, "OpenAI", FakeOpenAI)
    monkeypatch.setenv("DEEPSEEK_API_KEY", "unit-key")

    create_chat_client("deepseek")

    assert captured == {
        "api_key": "unit-key",
        "base_url": "https://api.deepseek.com",
    }


def test_create_chat_client_uses_custom_provider_from_registry(monkeypatch) -> None:
    captured = {}

    class FakeOpenAI:
        def __init__(self, **kwargs) -> None:
            captured.update(kwargs)

    monkeypatch.setattr(model_interface, "OpenAI", FakeOpenAI)
    monkeypatch.setitem(
        model_interface.MODEL_PROVIDERS,
        "xiaoma",
        {
            "aliases": ["xiaoma", "gpt-test", "gpt-5.5-high"],
            "api_key_env": "GPT_TEST_API_KEY",
            "base_url": "https://xiaoma.best/v1",
            "api_model": "gpt-5.5-high",
            "api_style": "chat_completions",
            "reasoning_effort": None,
        },
    )
    monkeypatch.setenv("GPT_TEST_API_KEY", "unit-key")

    create_chat_client("xiaoma")

    assert captured == {
        "api_key": "unit-key",
        "base_url": "https://xiaoma.best/v1",
    }


@pytest.mark.parametrize("name, endpoint, expected", [
    ("gpt-6.1-sol", "responses", {
        "model": "gpt-6.1-sol",
        "input": [{"role": "user", "content": "hello"}],
        "stream": False,
        "reasoning": {"effort": "high"},
    }),
    ("deepseek-flash", "chat_completions", {
        "model": "deepseek-flash",
        "messages": [{"role": "user", "content": "hello"}],
        "temperature": 0.1,
        "stream": False,
    }),
])
def test_call_chat_model_uses_configured_model_and_endpoint(name, endpoint, expected) -> None:
    captured: dict[str, object] = {}
    config = LLMConfig(name=name)

    class FakeEndpoint:
        def create(self, **kwargs):
            captured.update(kwargs)
            if endpoint == "responses":
                return SimpleNamespace(output_text="ok")
            return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content="ok"))])

    # Only expose the expected endpoint so incorrect routing fails immediately.
    client = (SimpleNamespace(responses=FakeEndpoint()) if endpoint == "responses"
              else SimpleNamespace(chat=SimpleNamespace(completions=FakeEndpoint())))
    call = ChatCall(
        provider=config.provider,
        model=config.api_model,
        messages=[{"role": "user", "content": "hello"}],
        temperature=config.temperature,
        reasoning_effort=config.reasoning_effort,
    )

    assert call_chat_model(client, call) == "ok"
    assert captured == expected


def test_call_chat_model_uses_chat_completions_create_for_custom_provider(monkeypatch) -> None:
    captured: dict[str, object] = {}

    class FakeCompletions:
        def create(self, **kwargs):
            captured.update(kwargs)
            return SimpleNamespace(
                choices=[SimpleNamespace(message=SimpleNamespace(content="ok"))]
            )

    client = SimpleNamespace(chat=SimpleNamespace(completions=FakeCompletions()))
    monkeypatch.setitem(
        model_interface.MODEL_PROVIDERS,
        "xiaoma",
        {
            "aliases": ["xiaoma", "gpt-test", "gpt-5.5-high"],
            "api_key_env": "GPT_TEST_API_KEY",
            "base_url": "https://xiaoma.best/v1",
            "api_model": "gpt-5.5-high",
            "api_style": "chat_completions",
            "reasoning_effort": None,
        },
    )
    call = ChatCall(
        provider="xiaoma",
        model="gpt-5.5-high",
        messages=[{"role": "user", "content": "hello"}],
        temperature=0.1,
    )

    assert call_chat_model(client, call) == "ok"
    assert captured == {
        "model": "gpt-5.5-high",
        "messages": [{"role": "user", "content": "hello"}],
        "temperature": 0.1,
        "stream": False,
    }


def test_provider_can_disable_temperature(monkeypatch) -> None:
    captured: dict[str, object] = {}

    class FakeCompletions:
        def create(self, **kwargs):
            captured.update(kwargs)
            return SimpleNamespace(
                choices=[SimpleNamespace(message=SimpleNamespace(content="ok"))]
            )

    monkeypatch.setitem(
        model_interface.MODEL_PROVIDERS,
        "no-temp",
        {
            "aliases": ["no-temp"],
            "api_key_env": "NO_TEMP_API_KEY",
            "base_url": None,
            "api_model": "no-temp-model",
            "api_style": "chat_completions",
            "reasoning_effort": None,
            "supports_temperature": False,
        },
    )
    client = SimpleNamespace(chat=SimpleNamespace(completions=FakeCompletions()))
    call = ChatCall(
        provider="no-temp",
        model="no-temp-model",
        messages=[{"role": "user", "content": "hello"}],
        temperature=0.1,
    )

    assert call_chat_model(client, call) == "ok"
    assert "temperature" not in captured


def test_call_chat_model_rejects_empty_response(monkeypatch) -> None:
    class FakeCompletions:
        def create(self, **kwargs):
            return SimpleNamespace(
                choices=[SimpleNamespace(message=SimpleNamespace(content=""))]
            )

    monkeypatch.setitem(
        model_interface.MODEL_PROVIDERS,
        "empty-chat",
        {
            "aliases": ["empty-chat"],
            "api_key_env": "EMPTY_CHAT_API_KEY",
            "base_url": None,
            "api_model": "empty-chat",
            "api_style": "chat_completions",
            "reasoning_effort": None,
        },
    )
    client = SimpleNamespace(chat=SimpleNamespace(completions=FakeCompletions()))
    call = ChatCall(
        provider="empty-chat",
        model="empty-chat",
        messages=[],
        temperature=0.1,
    )

    with pytest.raises(RuntimeError, match="empty-chat returned an empty response"):
        call_chat_model(client, call)


def test_call_chat_model_retries_transient_errors(monkeypatch) -> None:
    attempts = {"count": 0}
    monkeypatch.setattr(model_interface, "MODEL_RETRY_DELAYS_SEC", [0])

    class FakeResponses:
        def create(self, **kwargs):
            attempts["count"] += 1
            if attempts["count"] == 1:
                raise RuntimeError("Error code: 503 - system cpu overloaded")
            return SimpleNamespace(output_text="ok")

    client = SimpleNamespace(responses=FakeResponses())
    call = ChatCall(
        provider="gpt",
        model="gpt-5.5",
        messages=[{"role": "user", "content": "hello"}],
        temperature=0.1,
    )

    assert call_chat_model(client, call) == "ok"
    assert attempts["count"] == 2


def test_call_chat_model_retries_without_temperature_on_unsupported_error() -> None:
    captured: list[dict[str, object]] = []

    class FakeCompletions:
        def create(self, **kwargs):
            captured.append(kwargs)
            if len(captured) == 1:
                raise RuntimeError("Unsupported parameter: 'temperature' is not supported with this model")
            return SimpleNamespace(
                choices=[SimpleNamespace(message=SimpleNamespace(content="ok"))]
            )

    client = SimpleNamespace(chat=SimpleNamespace(completions=FakeCompletions()))
    call = ChatCall(
        provider="deepseek",
        model="deepseek-v4-pro",
        messages=[{"role": "user", "content": "hello"}],
        temperature=0.1,
    )

    assert call_chat_model(client, call) == "ok"
    assert "temperature" in captured[0]
    assert "temperature" not in captured[1]


def test_call_chat_model_does_not_retry_flagged_errors(monkeypatch) -> None:
    attempts = {"count": 0}
    monkeypatch.setattr(model_interface, "MODEL_RETRY_DELAYS_SEC", [0])

    class FakeResponses:
        def create(self, **kwargs):
            attempts["count"] += 1
            raise RuntimeError("Error code: 500 - content was flagged for possible cybersecurity risk")

    client = SimpleNamespace(responses=FakeResponses())
    call = ChatCall(
        provider="gpt",
        model="gpt-5.5",
        messages=[{"role": "user", "content": "hello"}],
        temperature=0.1,
    )

    with pytest.raises(RuntimeError, match="flagged"):
        call_chat_model(client, call)
    assert attempts["count"] == 1


@pytest.mark.parametrize("failure", [
    ConnectionError("connection lost"),
    TimeoutError("request timed out"),
    APIConnectionError(request=httpx.Request("POST", "https://model.invalid")),
])
def test_connection_failures_stop_after_bounded_retries(monkeypatch, failure) -> None:
    attempts = []
    monkeypatch.setattr(model_interface, "MODEL_RETRY_DELAYS_SEC", [0, 0])

    def fail(**kwargs):
        attempts.append(kwargs)
        raise failure

    client = SimpleNamespace(responses=SimpleNamespace(create=fail))
    call = ChatCall(provider="gpt", model="test-model", messages=[], temperature=None)
    with pytest.raises(type(failure)):
        call_chat_model(client, call)
    assert len(attempts) == 3


def test_structured_http_status_is_used_without_message_matching() -> None:
    class ServiceError(RuntimeError):
        status_code = 503

    assert model_interface.is_retryable_model_error(ServiceError("service down"))
    assert not model_interface.is_retryable_model_error(ServiceError("content was flagged"))
