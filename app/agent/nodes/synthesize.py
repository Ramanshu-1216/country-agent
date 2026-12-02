"""Step 4 - answer synthesis (LLM sees only the extracted facts)."""

import logging
from typing import Any

from app.agent.llm import LLMService
from app.agent.rendering import build_evidence
from app.agent.state import AgentState
from app.agent.tracing import NodeFn, traced
from app.core.errors import LLMUnavailableError
from app.core.metrics import UPSTREAM_ERRORS

logger = logging.getLogger(__name__)


def make_synthesize_answer(llm: LLMService) -> NodeFn:
    @traced("synthesize_answer")
    async def synthesize_answer(state: AgentState) -> dict[str, Any]:
        evidence = build_evidence(state["results"], state["intent"].unsupported_requests)
        try:
            answer = await llm.write_answer(state["question"], evidence)
        except LLMUnavailableError:
            # Degrade, don't fail: verify_grounding will render the deterministic answer.
            logger.warning("answer synthesis unavailable; falling back to template", exc_info=True)
            UPSTREAM_ERRORS.labels(dependency="openai", kind="synthesis").inc()
            return {
                "warnings": ["Answer phrasing service unavailable; showing structured answer."],
                "_detail": "llm unavailable -> template",
            }
        return {"answer": answer, "answer_source": "llm", "_detail": f"{len(answer)} chars"}

    return synthesize_answer
