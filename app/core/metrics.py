"""Prometheus metrics, exposed at /metrics."""

from prometheus_client import Counter, Histogram

REQUESTS = Counter(
    "country_agent_requests_total", "Questions handled, by outcome status", ["status"]
)
REQUEST_LATENCY = Histogram(
    "country_agent_request_seconds",
    "End-to-end latency of /api/ask",
    buckets=(0.25, 0.5, 1, 2, 3, 5, 8, 13, 21, 30),
)
NODE_LATENCY = Histogram(
    "country_agent_node_seconds",
    "Latency per graph node",
    ["node"],
    buckets=(0.005, 0.025, 0.1, 0.25, 0.5, 1, 2, 5, 10),
)
GROUNDING_FALLBACKS = Counter(
    "country_agent_grounding_fallbacks_total",
    "LLM answers replaced by the template answer",
    ["reason"],
)
UPSTREAM_ERRORS = Counter(
    "country_agent_upstream_errors_total", "Dependency failures", ["dependency", "kind"]
)
