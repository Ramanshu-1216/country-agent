"""End-to-end agent behaviour with a fake LLM and a mocked REST Countries API."""

import httpx
import respx

from app.agent.graph import build_graph
from app.tools.rest_countries import RestCountriesClient
from tests.conftest import FakeLLM, intent, mock_world


async def run(llm: FakeLLM, client: RestCountriesClient, question: str) -> dict:
    return await build_graph(llm, client).ainvoke({"question": question})


def nodes(state: dict) -> list[str]:
    return [t["node"] for t in state["trace"]]


async def test_happy_path_multi_field(api: respx.MockRouter, client: RestCountriesClient) -> None:
    mock_world(api)
    q = "What is the capital and population of Brazil?"
    llm = FakeLLM(
        {q: intent(["Brazil"], ["capital", "population"])},
        answer="Brazil's capital is Brasília and its population is 212,583,750.",
    )
    state = await run(llm, client, q)

    assert state["status"] == "answered"
    assert state["answer_source"] == "llm"
    assert "212,583,750" in state["answer"]
    assert nodes(state) == [
        "validate_input",
        "identify_intent",
        "fetch_countries",
        "extract_facts",
        "synthesize_answer",
        "verify_grounding",
    ]
    # The LLM only ever sees extracted display values, never the raw record.
    assert '"population": "212,583,750"' in llm.evidence_seen[0]
    assert "uuid" not in llm.evidence_seen[0]


async def test_multiple_countries_in_parallel(
    api: respx.MockRouter, client: RestCountriesClient
) -> None:
    mock_world(api)
    q = "Population of Germany and Japan?"
    llm = FakeLLM(
        {q: intent(["Germany", "Japan"], ["population"])},
        answer="Germany: 83,491,249. Japan: 123,210,000.",
    )
    state = await run(llm, client, q)
    assert state["status"] == "answered"
    assert [r.name for r in state["results"]] == ["Germany", "Japan"]


async def test_borders_are_resolved_to_names(
    api: respx.MockRouter, client: RestCountriesClient
) -> None:
    mock_world(api)
    q = "Which countries border Germany?"
    llm = FakeLLM({q: intent(["Germany"], ["borders"])}, answer="Austria, Switzerland, France.")
    state = await run(llm, client, q)
    assert state["results"][0].facts["borders"].display == "Austria, Switzerland, France"


async def test_hallucinated_number_falls_back_to_template(
    api: respx.MockRouter, client: RestCountriesClient
) -> None:
    mock_world(api)
    q = "What is the population of Germany?"
    llm = FakeLLM(
        {q: intent(["Germany"], ["population"])}, answer="Germany has roughly 84 million people."
    )
    state = await run(llm, client, q)
    assert state["answer_source"] == "template"
    assert state["answer"] == "Germany: Population: 83,491,249"
    assert any("verification" in w for w in state["warnings"])


async def test_synthesis_outage_degrades_to_template(
    api: respx.MockRouter, client: RestCountriesClient
) -> None:
    mock_world(api)
    q = "What currency does Japan use?"
    llm = FakeLLM({q: intent(["Japan"], ["currency"])}, fail_answer=True)
    state = await run(llm, client, q)
    assert state["status"] == "answered"
    assert state["answer_source"] == "template"
    assert state["answer"] == "Japan: Currency: Japanese yen (JPY, ¥)"


async def test_unsupported_field_is_partial_and_honest(
    api: respx.MockRouter, client: RestCountriesClient
) -> None:
    mock_world(api)
    q = "What is the GDP and population of Japan?"
    llm = FakeLLM({q: intent(["Japan"], ["population"], unsupported=["GDP"])}, fail_answer=True)
    state = await run(llm, client, q)
    assert state["status"] == "partial"
    assert "doesn't include: GDP" in state["answer"]


async def test_only_unsupported_field(api: respx.MockRouter, client: RestCountriesClient) -> None:
    mock_world(api)
    q = "Who is the president of Brazil?"
    llm = FakeLLM({q: intent(["Brazil"], [], unsupported=["president"])}, fail_answer=True)
    state = await run(llm, client, q)
    assert state["fields"] == []  # must NOT default to the overview
    assert state["status"] == "needs_clarification"
    assert "doesn't include: president" in state["answer"]


async def test_country_without_field_gets_overview(
    api: respx.MockRouter, client: RestCountriesClient
) -> None:
    mock_world(api)
    q = "Tell me about Japan"
    llm = FakeLLM({q: intent(["Japan"], [])}, fail_answer=True)
    state = await run(llm, client, q)
    assert set(state["results"][0].facts) >= {"capital", "population", "currency", "languages"}


async def test_ambiguous_country_asks_for_clarification(
    api: respx.MockRouter, client: RestCountriesClient
) -> None:
    mock_world(api)
    q = "What is the capital of Congo?"
    llm = FakeLLM({q: intent(["Congo"], ["capital"])})
    state = await run(llm, client, q)
    assert state["status"] == "needs_clarification"
    assert "Democratic Republic of the Congo, Republic of the Congo" in state["answer"]
    assert "synthesize_answer" not in nodes(state)  # no LLM call needed


async def test_mixed_found_and_not_found_is_partial(
    api: respx.MockRouter, client: RestCountriesClient
) -> None:
    mock_world(api)
    q = "Capital of Japan and Wakanda?"
    llm = FakeLLM(
        {q: intent(["Japan", "Wakanda"], ["capital"])},
        answer="Japan's capital is Tokyo; Wakanda wasn't found.",
    )
    state = await run(llm, client, q)
    assert state["status"] == "partial"
    assert [r.status for r in state["results"]] == ["found", "not_found"]


async def test_out_of_scope(client: RestCountriesClient) -> None:
    q = "Write me a poem about the sea"
    llm = FakeLLM({q: intent([], [], is_country_question=False)})
    state = await run(llm, client, q)
    assert state["status"] == "out_of_scope"
    assert nodes(state) == ["validate_input", "identify_intent", "respond_directly"]


async def test_no_country_named(client: RestCountriesClient) -> None:
    q = "What is the population?"
    state = await run(FakeLLM({q: intent([], ["population"])}), client, q)
    assert state["status"] == "needs_clarification"
    assert state["answer"] == "Which country would you like to know about?"


async def test_invalid_input_never_calls_llm(client: RestCountriesClient) -> None:
    llm = FakeLLM(fail_intent=True)
    for q in ["", "   ", "12345 ???", "x" * 501]:
        state = await run(llm, client, q)
        assert state["status"] == "invalid_input", q
        assert nodes(state) == ["validate_input", "respond_directly"]


async def test_intent_llm_outage(client: RestCountriesClient) -> None:
    state = await run(FakeLLM(fail_intent=True), client, "Capital of France?")
    assert state["status"] == "error"
    assert state["error_code"] == "llm_unavailable"


async def test_upstream_outage(api: respx.MockRouter, client: RestCountriesClient) -> None:
    api.get(path__regex=r".*").mock(return_value=httpx.Response(503))
    q = "Capital of France?"
    state = await run(FakeLLM({q: intent(["France"], ["capital"])}), client, q)
    assert state["status"] == "error"
    assert state["error_code"] == "upstream_unavailable"
    assert "temporarily unavailable" in state["answer"]


async def test_too_many_countries_is_capped(
    api: respx.MockRouter, client: RestCountriesClient
) -> None:
    mock_world(api)
    q = "populations"
    names = ["Canada", "Germany", "Japan", "Brazil", "India", "Canada"]
    llm = FakeLLM({q: intent(names, ["population"])}, fail_answer=True)
    state = await build_graph(llm, client, max_countries=3).ainvoke({"question": q})
    assert len(state["results"]) == 3
    assert any("first 3" in w for w in state["warnings"])


async def test_duplicate_mentions_are_looked_up_once(
    api: respx.MockRouter, client: RestCountriesClient
) -> None:
    mock_world(api)
    q = "Japan vs japan"
    llm = FakeLLM(
        {q: intent([("Japan", "Japan"), ("japan", "japan")], ["capital"])}, fail_answer=True
    )
    state = await run(llm, client, q)
    assert len(state["results"]) == 1
