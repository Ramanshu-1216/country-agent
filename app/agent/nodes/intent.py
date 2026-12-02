"""Step 1 - intent / field identification (LLM, structured output)."""

import logging
from typing import Any

from app.agent.llm import LLMService
from app.agent.state import AgentState
from app.agent.tracing import NodeFn, traced
from app.core.errors import LLMUnavailableError
from app.core.metrics import UPSTREAM_ERRORS
from app.tools.field_map import OVERVIEW_FIELDS, SUPPORTED_FIELDS

logger = logging.getLogger(__name__)


def make_identify_intent(llm: LLMService, max_countries: int) -> NodeFn:
    @traced("identify_intent")
    async def identify_intent(state: AgentState) -> dict[str, Any]:
        try:
            intent = await llm.identify_intent(state["question"])
        except LLMUnavailableError:
            logger.exception("intent extraction unavailable")
            UPSTREAM_ERRORS.labels(dependency="openai", kind="intent").inc()
            return {
                "status": "error",
                "error_code": "llm_unavailable",
                "answer": "The service is temporarily unable to process questions. Please try again shortly.",
                "answer_source": "system",
                "_detail": "llm unavailable",
            }

        if not intent.is_country_question:
            return {
                "intent": intent,
                "status": "out_of_scope",
                "answer": (
                    "I can only answer factual questions about countries - for example their capital, "
                    "population, currency, languages or neighbours."
                ),
                "answer_source": "system",
                "_detail": "not a country question",
            }

        if not intent.countries:
            return {
                "intent": intent,
                "status": "needs_clarification",
                "answer": "Which country would you like to know about?",
                "answer_source": "system",
                "_detail": "no country identified",
            }

        warnings: list[str] = []
        if len(intent.countries) > max_countries:
            warnings.append(f"Only the first {max_countries} countries were looked up.")
            intent = intent.model_copy(update={"countries": intent.countries[:max_countries]})

        # Defence in depth: the schema already constrains fields, but never trust model output.
        fields = [f for f in dict.fromkeys(intent.fields) if f in SUPPORTED_FIELDS]
        if not fields and not intent.unsupported_requests:
            fields = list(OVERVIEW_FIELDS)

        names = ", ".join(c.name for c in intent.countries)
        return {
            "intent": intent,
            "fields": fields,
            "warnings": warnings,
            "_detail": f"countries=[{names}] fields={fields} unsupported={intent.unsupported_requests}",
        }

    return identify_intent
