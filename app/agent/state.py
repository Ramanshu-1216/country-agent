"""Typed state that flows through the LangGraph agent, plus the LLM's structured-output schema."""

from __future__ import annotations

import operator
from typing import Annotated, Any, Literal, TypedDict

from pydantic import BaseModel, Field

from app.tools.field_map import FieldName

Status = Literal[
    "answered",  # every requested fact was found
    "partial",  # some facts found, some missing / unresolved
    "needs_clarification",  # nothing answerable yet: unknown or ambiguous country, no country named
    "out_of_scope",  # not a question about countries
    "invalid_input",  # failed input validation
    "error",  # an upstream dependency failed
]
AnswerSource = Literal["llm", "template", "system"]


# --- LLM structured output (strict JSON schema: every field required, no defaults) -----------
class CountryMention(BaseModel):
    mention: str = Field(description="The country exactly as the user wrote it.")
    name: str = Field(
        description=(
            "Standard English common name of the country, with spelling corrected and "
            "abbreviations expanded (e.g. 'Germny' -> 'Germany', 'USA' -> 'United States'). "
            "If the mention is genuinely ambiguous (e.g. 'Congo', 'Korea'), keep it as written."
        )
    )


class Intent(BaseModel):
    is_country_question: bool = Field(
        description="True if the user is asking for factual information about one or more countries."
    )
    countries: list[CountryMention] = Field(
        description="Countries the question is about, in order mentioned."
    )
    fields: list[FieldName] = Field(description="Supported attributes the user is asking for.")
    unsupported_requests: list[str] = Field(
        description=(
            "Short labels for things the user asked about that are NOT in the supported attribute "
            "list (e.g. 'GDP', 'president', 'climate'). Empty if none."
        )
    )


# --- Per-country outcome ---------------------------------------------------------------------
class FactOut(BaseModel):
    value: Any
    display: str


class CountryResult(BaseModel):
    query: str
    status: Literal["found", "not_found", "ambiguous", "error"]
    name: str | None = None
    matched_by: str | None = None
    facts: dict[str, FactOut] = Field(default_factory=dict)
    missing_fields: list[str] = Field(default_factory=list)
    candidates: list[str] = Field(default_factory=list)
    flag_png: str | None = None


class TraceEvent(TypedDict):
    node: str
    ms: float
    detail: str


class AgentState(TypedDict, total=False):
    question: str
    intent: Intent
    fields: list[str]
    results: list[CountryResult]
    records: list[
        dict[str, Any] | None
    ]  # raw API records, parallel to `results`; never sent to the LLM
    answer: str
    answer_source: AnswerSource
    status: Status
    error_code: str
    warnings: Annotated[list[str], operator.add]
    trace: Annotated[list[TraceEvent], operator.add]
