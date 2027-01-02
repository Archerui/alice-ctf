from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

from .model_interface import ChatCall, Message, call_chat_model_detailed, create_chat_client
from .schema import LLMConfig


class LLMClient(Protocol):
    def complete(
        self,
        messages: list[Message],
        *,
        model: str,
        temperature: float | None,
        reasoning_effort: str | None = None,
    ) -> str:
        ...


def create_llm_client(model_config: LLMConfig) -> LLMClient:
    return OpenAICompatibleClient(model_config.provider)


class OpenAICompatibleClient:
    def __init__(self, provider: str, api_key: str | None = None) -> None:
        self.provider = provider
        self.client = create_chat_client(provider, api_key)
        self.last_usage: dict[str, int] | None = None
        self.last_reasoning_content: str | None = None

    def complete(
        self,
        messages: list[Message],
        *,
        model: str,
        temperature: float | None,
        reasoning_effort: str | None = None,
    ) -> str:
        self.last_usage = None
        self.last_reasoning_content = None
        result = call_chat_model_detailed(
            self.client,
            ChatCall(
                provider=self.provider,
                model=model,
                messages=messages,
                temperature=temperature,
                reasoning_effort=reasoning_effort,
            ),
        )
        self.last_usage = result.usage
        self.last_reasoning_content = result.reasoning_content
        return result.text


class DeepSeekClient(OpenAICompatibleClient):
    def __init__(self, api_key: str | None = None) -> None:
        super().__init__("deepseek", api_key)


class OpenAIClient(OpenAICompatibleClient):
    def __init__(self, api_key: str | None = None) -> None:
        super().__init__("gpt", api_key)


@dataclass
class StaticLLMClient:
    response: str
    last_usage: dict[str, int] | None = None
    last_reasoning_content: str | None = None

    def complete(
        self,
        messages: list[Message],
        *,
        model: str,
        temperature: float | None,
        reasoning_effort: str | None = None,
    ) -> str:
        return self.response
