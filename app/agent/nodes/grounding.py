"""Step 5 - grounding check. Reject LLM answers containing numbers not present in the evidence."""

import logging
from typing import Any

from app.agent.rendering import build_evidence, template_answer, ungrounded_numbers
from app.agent.state import AgentState
from app.agent.tracing import traced
from app.core.metrics import GROUNDING_FALLBACKS

logger = logging.getLogger(__name__)


@traced("verify_grounding")
async def verify_grounding(state: AgentState) -> dict[str, Any]:
    unsupported = state["intent"].unsupported_requests
    fallback = template_answer(state["results"], unsupported)
    answer = state.get("answer")

    if not answer:
        GROUNDING_FALLBACKS.labels(reason="no_llm_answer").inc()
        return {
            "answer": fallback,
            "answer_source": "template",
            "_detail": "no LLM answer -> template",
        }

    evidence = build_evidence(state["results"], unsupported)
    bad = ungrounded_numbers(answer, evidence)
    if bad:
        GROUNDING_FALLBACKS.labels(reason="ungrounded_number").inc()
        logger.warning(
            "ungrounded numbers in LLM answer", extra={"numbers": sorted(bad), "answer": answer}
        )
        return {
            "answer": fallback,
            "answer_source": "template",
            "warnings": ["Generated answer failed verification; showing structured answer."],
            "_detail": f"ungrounded numbers {sorted(bad)} -> template",
        }
    return {"_detail": "passed"}
