"""LLM access behind a narrow interface.

Nodes depend on the `LLMService` protocol, not on OpenAI. That keeps the graph testable with a
fake, and makes swapping providers (Azure OpenAI, Anthropic, a local model) a one-class change.
"""

from __future__ import annotations

import logging
from typing import Protocol

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI

from app.agent.prompts import ANSWER_SYSTEM, ANSWER_USER, INTENT_SYSTEM
from app.agent.state import Intent
from app.core.config import Settings
from app.core.errors import LLMUnavailableError

logger = logging.getLogger(__name__)


class LLMService(Protocol):
    async def identify_intent(self, question: str) -> Intent: ...

    async def write_answer(self, question: str, evidence: str) -> str: ...


class ChatModelLLMService:
    """`LLMService` backed by any LangChain chat model that supports structured output."""

    def __init__(self, model: BaseChatModel) -> None:
        self._model = model
        self._intent_model = model.with_structured_output(Intent, method="json_schema", strict=True)

    async def identify_intent(self, question: str) -> Intent:
        try:
            result = await self._intent_model.ainvoke(
                [SystemMessage(INTENT_SYSTEM), HumanMessage(question)]
            )
        except Exception as exc:
            raise LLMUnavailableError(f"intent extraction failed: {type(exc).__name__}") from exc
        if not isinstance(result, Intent):
            raise LLMUnavailableError("intent extraction returned an unexpected type")
        return result

    async def write_answer(self, question: str, evidence: str) -> str:
        try:
            message = await self._model.ainvoke(
                [
                    SystemMessage(ANSWER_SYSTEM),
                    HumanMessage(ANSWER_USER.format(question=question, evidence=evidence)),
                ]
            )
        except Exception as exc:
            raise LLMUnavailableError(f"answer synthesis failed: {type(exc).__name__}") from exc
        text = str(message.text).strip()
        if not text:
            raise LLMUnavailableError("answer synthesis returned empty text")
        return text


def build_openai_service(settings: Settings) -> ChatModelLLMService:
    model = ChatOpenAI(
        model=settings.openai_model,
        api_key=settings.openai_api_key,
        temperature=0,
        timeout=settings.openai_timeout_s,
        max_retries=settings.openai_max_retries,
        max_tokens=settings.openai_max_output_tokens,
    )
    return ChatModelLLMService(model)
