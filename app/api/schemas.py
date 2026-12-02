"""Public request/response contract of the HTTP API."""

from typing import Any, Literal

from pydantic import BaseModel, Field

from app.agent.state import AnswerSource, Status


class AskRequest(BaseModel):
    question: str = Field(
        min_length=1, max_length=2000, examples=["What is the capital and population of Brazil?"]
    )


class FactView(BaseModel):
    value: Any
    display: str


class CountryView(BaseModel):
    query: str = Field(description="The country as written in the question")
    status: Literal["found", "not_found", "ambiguous", "error"]
    name: str | None = Field(None, description="Resolved common name")
    matched_by: str | None = Field(
        None, description="How the name was resolved (iso_code, exact_name, ...)"
    )
    facts: dict[str, FactView] = Field(default_factory=dict)
    missing_fields: list[str] = Field(default_factory=list)
    candidates: list[str] = Field(default_factory=list)
    flag_png: str | None = None


class TraceView(BaseModel):
    node: str
    ms: float
    detail: str


class AskResponse(BaseModel):
    request_id: str
    status: Status
    answer: str
    answer_source: AnswerSource = Field(
        description="llm = generated & verified, template = deterministic, system = guardrail"
    )
    countries: list[CountryView] = Field(default_factory=list)
    requested_fields: list[str] = Field(default_factory=list)
    unsupported_requests: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    trace: list[TraceView] = Field(default_factory=list)
    latency_ms: float
    source: str = "REST Countries API v5 (restcountries.com)"


class ErrorResponse(BaseModel):
    request_id: str
    error: str
    message: str
