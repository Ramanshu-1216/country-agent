"""Shared test fixtures: realistic v5 records, a fake LLM, and a mocked REST Countries API."""

from __future__ import annotations

import copy
import json
import os
from collections.abc import AsyncIterator, Callable
from pathlib import Path
from typing import Any

import httpx
import pytest
import respx

os.environ.setdefault("OPENAI_API_KEY", "test-openai-key")
os.environ.setdefault("RESTCOUNTRIES_API_KEY", "test-rc-key")

from app.agent.state import CountryMention, Intent
from app.core.errors import LLMUnavailableError
from app.tools.rest_countries import RestCountriesClient

BASE = "https://rc.test/countries/v5"
CANADA: dict[str, Any] = json.loads(
    (Path(__file__).parent / "fixtures" / "canada.json").read_text(encoding="utf-8")
)


def make_country(common: str, **overrides: Any) -> dict[str, Any]:
    """A realistic record shaped exactly like Canada's, with the given overrides."""
    c = copy.deepcopy(CANADA)
    c["names"] = {
        "common": common,
        "official": overrides.pop("official", common),
        "alternates": overrides.pop("alternates", []),
        "native": overrides.pop("native", {}),
    }
    c["codes"] = {
        "alpha_2": overrides.pop("alpha_2", common[:2].upper()),
        "alpha_3": overrides.pop("alpha_3", common[:3].upper()),
    }
    for key, value in overrides.items():
        c[key] = value
    return c


GERMANY = make_country(
    "Germany",
    official="Federal Republic of Germany",
    alpha_2="DE",
    alpha_3="DEU",
    native={"deu": {"common": "Deutschland", "official": "Bundesrepublik Deutschland"}},
    population=83491249,
    capitals=[{"name": "Berlin", "attributes": {"primary": True}}],
    currencies=[{"code": "EUR", "name": "Euro", "symbol": "€"}],
    languages=[{"name": "German"}],
    borders=["AUT", "CHE", "FRA"],
    region="Europe",
)
JAPAN = make_country(
    "Japan",
    alpha_2="JP",
    alpha_3="JPN",
    population=123210000,
    capitals=[{"name": "Tokyo", "attributes": {"primary": True}}],
    currencies=[{"code": "JPY", "name": "Japanese yen", "symbol": "¥"}],
    languages=[{"name": "Japanese"}],
    region="Asia",
)
BRAZIL = make_country(
    "Brazil",
    alpha_2="BR",
    alpha_3="BRA",
    population=212583750,
    capitals=[{"name": "Brasília", "attributes": {"primary": True}}],
    region="Americas",
)
INDIA = make_country("India", alpha_2="IN", alpha_3="IND", population=1417492000)
BIOT = make_country("British Indian Ocean Territory", alpha_2="IO", alpha_3="IOT", population=0)
# Names as the live v5 API has them: the Republic of the Congo's *common* name is plain "Congo",
# so an exact-name lookup for "Congo" hits it even though people often mean the DRC.
DR_CONGO = make_country(
    "DRC",
    official="Democratic Republic of the Congo",
    alternates=["Congo-Kinshasa", "DR Congo", "Zaire"],
    alpha_3="COD",
    population=112832000,
)
ROC = make_country(
    "Congo",
    official="Republic of the Congo",
    alternates=["Congo-Brazzaville"],
    alpha_3="COG",
    population=6142180,
)


def page(*objects: dict[str, Any], more: bool = False) -> dict[str, Any]:
    return {
        "data": {
            "objects": list(objects),
            "meta": {"total": len(objects), "count": len(objects), "more": more},
        }
    }


@pytest.fixture
def api() -> respx.MockRouter:
    with respx.mock(base_url=BASE, assert_all_called=False) as router:
        yield router


@pytest.fixture
async def client() -> AsyncIterator[RestCountriesClient]:
    rc = RestCountriesClient(httpx.AsyncClient(base_url=BASE), max_attempts=3, cache_ttl_s=60)
    yield rc
    await rc.aclose()


def mock_world(api: respx.MockRouter) -> None:
    """Mock the endpoints the agent uses, for a small world of countries."""
    exact = {c["names"]["common"].lower(): c for c in (CANADA, GERMANY, JAPAN, BRAZIL, INDIA, ROC)}

    def by_common(request: httpx.Request, name: str) -> httpx.Response:
        hit = exact.get(name.lower())
        return httpx.Response(200, json=page(hit)) if hit else httpx.Response(200, json=page())

    api.get(path__regex=r"/names\.common/(?P<name>.+)$").mock(side_effect=by_common)

    def name_search(request: httpx.Request) -> httpx.Response:
        q = request.url.params["q"].lower()
        if q == "congo":
            return httpx.Response(200, json=page(DR_CONGO, ROC))
        if q == "deutschland":
            return httpx.Response(200, json=page(GERMANY))
        return httpx.Response(200, json=page())

    api.get("/name").mock(side_effect=name_search)
    api.get("/names.translations").mock(return_value=httpx.Response(200, json=page()))
    api.get("").mock(
        return_value=httpx.Response(
            200,
            json=page(
                {"names": {"common": "Austria"}, "codes": {"alpha_3": "AUT"}},
                {"names": {"common": "Switzerland"}, "codes": {"alpha_3": "CHE"}},
                {"names": {"common": "France"}, "codes": {"alpha_3": "FRA"}},
                {"names": {"common": "Germany"}, "codes": {"alpha_3": "DEU"}},
            ),
        )
    )


class FakeLLM:
    """Deterministic stand-in for the OpenAI service."""

    def __init__(
        self,
        intents: dict[str, Intent] | None = None,
        answer: Callable[[str, str], str] | str | None = None,
        fail_intent: bool = False,
        fail_answer: bool = False,
    ) -> None:
        self.intents = intents or {}
        self.answer = answer
        self.fail_intent = fail_intent
        self.fail_answer = fail_answer
        self.evidence_seen: list[str] = []

    async def identify_intent(self, question: str) -> Intent:
        if self.fail_intent:
            raise LLMUnavailableError("boom")
        return self.intents[question]

    async def write_answer(self, question: str, evidence: str) -> str:
        self.evidence_seen.append(evidence)
        if self.fail_answer:
            raise LLMUnavailableError("boom")
        if callable(self.answer):
            return self.answer(question, evidence)
        return self.answer or "ok"


def intent(
    countries: list[str] | list[tuple[str, str]],
    fields: list[str],
    unsupported: list[str] | None = None,
    is_country_question: bool = True,
) -> Intent:
    mentions = [
        CountryMention(mention=c, name=c)
        if isinstance(c, str)
        else CountryMention(mention=c[0], name=c[1])
        for c in countries
    ]
    return Intent(
        is_country_question=is_country_question,
        countries=mentions,
        fields=fields,  # type: ignore[arg-type]
        unsupported_requests=unsupported or [],
    )
