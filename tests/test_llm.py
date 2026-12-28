from types import SimpleNamespace

from alice_ctf import llm


def test_create_llm_client_uses_model_provider(monkeypatch) -> None:
    captured = {}

    def fake_create_chat_client(provider, api_key=None):
        captured["provider"] = provider
        captured["api_key"] = api_key
        return SimpleNamespace()

    monkeypatch.setattr(llm, "create_chat_client", fake_create_chat_client)

    client = llm.create_llm_client(SimpleNamespace(provider="xiaoma"))

    assert isinstance(client, llm.OpenAICompatibleClient)
    assert captured == {"provider": "xiaoma", "api_key": None}
