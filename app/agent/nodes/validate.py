"""Step 0 - input validation. Cheap deterministic guards before spending an LLM call."""

import re
import unicodedata
from typing import Any

from app.agent.state import AgentState
from app.agent.tracing import NodeFn, traced

_CONTROL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")


def make_validate_input(max_chars: int) -> NodeFn:
    @traced("validate_input")
    async def validate_input(state: AgentState) -> dict[str, Any]:
        raw = state.get("question", "")
        question = _CONTROL.sub("", unicodedata.normalize("NFC", raw)).strip()
        question = re.sub(r"\s+", " ", question)

        problem = None
        if not question:
            problem = "Please ask a question about a country, e.g. “What is the capital of Japan?”"
        elif len(question) > max_chars:
            problem = (
                f"Your question is too long ({len(question)} characters; the limit is {max_chars})."
            )
        elif not any(ch.isalpha() for ch in question):
            problem = "That doesn't look like a question. Try e.g. “What currency does Brazil use?”"

        if problem:
            return {
                "question": question,
                "status": "invalid_input",
                "answer": problem,
                "answer_source": "system",
                "_detail": "rejected",
            }
        return {"question": question, "_detail": "ok"}

    return validate_input
