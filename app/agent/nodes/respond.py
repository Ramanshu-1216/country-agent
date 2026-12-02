"""Terminal node for paths that never reach the LLM answer step.

Covers rejected input, out-of-scope questions, LLM outages during intent extraction, and lookups
where nothing could be resolved (unknown / ambiguous country, upstream down). The message is
deterministic so these paths stay fast, cheap and predictable.
"""

from typing import Any

from app.agent.rendering import template_answer
from app.agent.state import AgentState
from app.agent.tracing import traced


@traced("respond_directly")
async def respond_directly(state: AgentState) -> dict[str, Any]:
    if state.get("answer"):  # message already set by validate_input / identify_intent
        return {"_detail": state.get("status", "")}

    results = state.get("results", [])
    intent = state.get("intent")
    unsupported = intent.unsupported_requests if intent else []
    update: dict[str, Any] = {
        "answer": template_answer(results, unsupported) or "I couldn't answer that question.",
        "answer_source": "template",
        "_detail": state.get("status", ""),
    }
    if state.get("status") == "error":
        update["error_code"] = "upstream_unavailable"
    return update
