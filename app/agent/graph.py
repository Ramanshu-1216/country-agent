"""LangGraph wiring.

  START
    │
validate_input ──(invalid)──────────────────────────────┐
    │                                                   │
identify_intent ──(out of scope / no country / LLM down)┤
    │                                                   │
fetch_countries                                         │
    │                                                   │
extract_facts ──(nothing resolved)──────────────────────┤
    │                                                   ▼
synthesize_answer                               respond_directly
    │                                                   │
verify_grounding                                        │
    │                                                   │
   END ◄────────────────────────────────────────────────┘
"""

from __future__ import annotations

from typing import Literal

from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph

from app.agent.llm import LLMService
from app.agent.nodes import (
    make_extract_facts,
    make_fetch_countries,
    make_identify_intent,
    make_synthesize_answer,
    make_validate_input,
    respond_directly,
    verify_grounding,
)
from app.agent.state import AgentState
from app.tools.rest_countries import RestCountriesClient


def _after_validate(state: AgentState) -> Literal["identify_intent", "respond_directly"]:
    return "respond_directly" if state.get("status") == "invalid_input" else "identify_intent"


def _after_intent(state: AgentState) -> Literal["fetch_countries", "respond_directly"]:
    return "respond_directly" if state.get("status") else "fetch_countries"


def _after_extract(state: AgentState) -> Literal["synthesize_answer", "respond_directly"]:
    has_facts = any(r.status == "found" for r in state.get("results", []))
    return "synthesize_answer" if has_facts else "respond_directly"


def build_graph(
    llm: LLMService,
    client: RestCountriesClient,
    *,
    max_question_chars: int = 500,
    max_countries: int = 5,
) -> CompiledStateGraph[AgentState, None, AgentState, AgentState]:
    graph = StateGraph(AgentState)

    graph.add_node("validate_input", make_validate_input(max_question_chars))
    graph.add_node("identify_intent", make_identify_intent(llm, max_countries))
    graph.add_node("fetch_countries", make_fetch_countries(client))
    graph.add_node("extract_facts", make_extract_facts(client))
    graph.add_node("synthesize_answer", make_synthesize_answer(llm))
    graph.add_node("verify_grounding", verify_grounding)
    graph.add_node("respond_directly", respond_directly)

    graph.add_edge(START, "validate_input")
    graph.add_conditional_edges("validate_input", _after_validate)
    graph.add_conditional_edges("identify_intent", _after_intent)
    graph.add_edge("fetch_countries", "extract_facts")
    graph.add_conditional_edges("extract_facts", _after_extract)
    graph.add_edge("synthesize_answer", "verify_grounding")
    graph.add_edge("verify_grounding", END)
    graph.add_edge("respond_directly", END)

    return graph.compile(name="country_agent")
