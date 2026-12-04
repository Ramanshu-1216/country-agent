"""Typed errors. Each layer raises the most specific type so callers can branch on it."""


class CountryAgentError(Exception):
    """Base class for all application errors."""


class UpstreamError(CountryAgentError):
    """A REST Countries call failed: 5xx, timeout, network, or a request the API rejected."""


class UpstreamAuthError(UpstreamError):
    """REST Countries rejected our API key (401) or the account is frozen (403)."""


class UpstreamRateLimited(UpstreamError):
    """REST Countries rate-limited us (429) and retries were exhausted."""


class LLMUnavailableError(CountryAgentError):
    """The LLM provider failed or returned something unusable after retries."""
