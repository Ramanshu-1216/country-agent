"""Application settings, loaded from environment variables (and `.env` in development).

Every tunable lives here so behaviour can be changed per environment without code changes.
Required secrets have no defaults: the service refuses to start without them (fail fast).
"""

from functools import lru_cache
from typing import Literal

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    # --- Service -------------------------------------------------------------------------
    app_name: str = "country-agent"
    environment: Literal["development", "staging", "production", "test"] = "development"
    log_level: str = "INFO"
    log_format: Literal["json", "text"] = "json"
    cors_allow_origins: list[str] = Field(default_factory=list)

    # --- Request guards ------------------------------------------------------------------
    max_question_chars: int = 500
    request_timeout_s: float = 30.0
    rate_limit_per_minute: int = 30  # per client IP; 0 disables
    # Backstop across *all* clients: caps LLM spend even if per-IP limiting is evaded. 0 disables.
    global_rate_limit_per_minute: int = 300

    # --- Client IP resolution (rate limiting + access logs) ------------------------------
    # Never trust the leftmost X-Forwarded-For entry: the caller controls it. Either name a
    # header that the edge *overwrites* (Render/Cloudflare: "CF-Connecting-IP"), or say how
    # many proxies append to X-Forwarded-For and the IP is read that many entries from the right.
    # Neither set -> the TCP peer address is used.
    client_ip_header: str | None = None
    trusted_proxy_hops: int = Field(default=0, ge=0)
    ready_cache_ttl_s: float = 15.0  # /ready is public; don't let it hammer the upstream

    # --- LLM (OpenAI) --------------------------------------------------------------------
    openai_api_key: SecretStr
    openai_model: str = "gpt-4.1-mini"
    openai_timeout_s: float = 20.0
    openai_max_retries: int = 2
    openai_max_output_tokens: int = 512  # bounds cost + latency; answers are a few sentences

    # --- REST Countries v5 ---------------------------------------------------------------
    restcountries_api_key: SecretStr
    restcountries_base_url: str = "https://api.restcountries.com/countries/v5"
    restcountries_timeout_s: float = 6.0
    restcountries_max_attempts: int = 3
    # Upstream edge limit is 20 requests / 10 s per key; keep in-flight calls well below it.
    restcountries_max_concurrency: int = 4
    country_cache_ttl_s: int = 6 * 60 * 60  # population syncs every 4h upstream
    country_cache_size: int = 512
    directory_ttl_s: int = 24 * 60 * 60

    # --- Agent ---------------------------------------------------------------------------
    max_countries_per_question: int = 5


@lru_cache
def get_settings() -> Settings:
    return Settings()
