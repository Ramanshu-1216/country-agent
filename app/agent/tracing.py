"""Node instrumentation: timing, structured logs, Prometheus metrics and a user-visible trace."""

from __future__ import annotations

import functools
import logging
import time
from collections.abc import Awaitable, Callable
from typing import Any, Protocol

from app.agent.state import AgentState
from app.core.metrics import NODE_LATENCY

logger = logging.getLogger("app.agent")


class NodeFn(Protocol):
    """Signature LangGraph expects for a node (the parameter must be named `state`)."""

    def __call__(self, state: AgentState) -> Awaitable[dict[str, Any]]: ...


def traced(name: str) -> Callable[[Callable[[AgentState], Awaitable[dict[str, Any]]]], NodeFn]:
    """Wrap a node so it records duration and a one-line `detail` in `state.trace`.

    Nodes return their normal partial-state update and may include a `_detail` key, which is
    moved into the trace event rather than written to state.
    """

    def decorator(fn: Callable[[AgentState], Awaitable[dict[str, Any]]]) -> NodeFn:
        @functools.wraps(fn)
        async def wrapper(state: AgentState) -> dict[str, Any]:
            started = time.perf_counter()
            try:
                update = await fn(state)
            except Exception:
                logger.exception("node failed", extra={"node": name})
                raise
            ms = round((time.perf_counter() - started) * 1000, 1)
            detail = str(update.pop("_detail", ""))
            NODE_LATENCY.labels(node=name).observe(ms / 1000)
            logger.info("node completed", extra={"node": name, "ms": ms, "detail": detail})
            update["trace"] = [{"node": name, "ms": ms, "detail": detail}]
            return update

        return wrapper

    return decorator
