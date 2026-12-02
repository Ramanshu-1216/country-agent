"""Contract test for the OpenAI integration, using OpenAI's real wire format (no network)."""

import json

import httpx
import pytest
from langchain_openai import ChatOpenAI

from app.agent.llm import ChatModelLLMService
from app.core.errors import LLMUnavailableError


def completion(content: str) -> httpx.Response:
    return httpx.Response(
        200,
        json={
            "id": "chatcmpl-1",
            "object": "chat.completion",
            "created": 1,
            "model": "gpt-4.1-mini",
            "choices": [
                {
                    "index": 0,
                    "finish_reason": "stop",
                    "message": {"role": "assistant", "content": content},
                }
            ],
            "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
        },
    )


def service(handler: object) -> ChatModelLLMService:
    model = ChatOpenAI(
        model="gpt-4.1-mini",
        api_key="sk-test",
        temperature=0,
        max_retries=0,  # type: ignore[arg-type]
        http_async_client=httpx.AsyncClient(transport=httpx.MockTransport(handler)),
    )  # type: ignore[arg-type]
    return ChatModelLLMService(model)


async def test_intent_uses_strict_json_schema() -> None:
    sent: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        sent.append(json.loads(request.content))
        return completion(
            json.dumps(
                {
                    "is_country_question": True,
                    "countries": [{"mention": "brasil", "name": "Brazil"}],
                    "fields": ["capital", "population"],
                    "unsupported_requests": [],
                }
            )
        )

    intent = await service(handler).identify_intent("capital and population of brasil")
    assert intent.countries[0].name == "Brazil"
    assert intent.fields == ["capital", "population"]

    body = sent[0]
    assert body["temperature"] == 0
    schema = body["response_format"]["json_schema"]
    assert body["response_format"]["type"] == "json_schema" and schema["strict"] is True
    assert schema["schema"]["additionalProperties"] is False
    assert "population" in schema["schema"]["properties"]["fields"]["items"]["enum"]


async def test_answer_text_is_returned() -> None:
    text = await service(lambda _: completion("  Brasília.  ")).write_answer("q", "{}")
    assert text == "Brasília."


@pytest.mark.parametrize(
    "response", [httpx.Response(500, json={"error": {"message": "x"}}), completion("not json")]
)
async def test_provider_failures_become_llm_unavailable(response: httpx.Response) -> None:
    with pytest.raises(LLMUnavailableError):
        await service(lambda _: response).identify_intent("q")


async def test_empty_answer_is_rejected() -> None:
    with pytest.raises(LLMUnavailableError, match="empty"):
        await service(lambda _: completion("   ")).write_answer("q", "{}")


def test_openai_output_is_token_capped() -> None:
    from app.agent.llm import build_openai_service
    from app.core.config import Settings

    settings = Settings(
        openai_api_key="k",  # type: ignore[arg-type]
        restcountries_api_key="k",  # type: ignore[arg-type]
        openai_max_output_tokens=300,
    )
    model = build_openai_service(settings)._model
    assert isinstance(model, ChatOpenAI) and model.max_tokens == 300
