import asyncio

import httpx
import pytest
import respx

from app.core.errors import UpstreamAuthError, UpstreamError, UpstreamRateLimited
from app.tools.rest_countries import RestCountriesClient, normalise
from tests.conftest import BIOT, CANADA, DR_CONGO, GERMANY, INDIA, ROC, make_country, page


def test_normalise_strips_case_accents_punctuation_and_article() -> None:
    assert normalise("  Côte d'Ivoire ") == "cote d ivoire"
    assert normalise("The Gambia") == "gambia"


async def test_exact_common_name(api: respx.MockRouter, client: RestCountriesClient) -> None:
    route = api.get("/names.common/Canada").mock(
        return_value=httpx.Response(200, json=page(CANADA))
    )
    res = await client.resolve("Canada")
    assert res.status == "found" and res.matched_by == "exact_name"
    assert res.country and res.country["population"] == 41798407
    # heavy branches are trimmed from every request
    assert "names.translations" in route.calls.last.request.url.params["response_fields_omit"]


async def test_iso_code_lookup(api: respx.MockRouter, client: RestCountriesClient) -> None:
    api.get("/codes.alpha_3/DEU").mock(return_value=httpx.Response(200, json=page(GERMANY)))
    res = await client.resolve("deu")
    assert res.status == "found" and res.matched_by == "iso_code"


async def test_short_name_that_is_not_a_code_falls_through(
    api: respx.MockRouter, client: RestCountriesClient
) -> None:
    api.get("/codes.alpha_2/XY").mock(return_value=httpx.Response(200, json=page()))
    # Live v5: a miss is 200 with an empty list, never a 404.
    api.get("/names.common/xy").mock(return_value=httpx.Response(200, json=page()))
    api.get("/name").mock(return_value=httpx.Response(200, json=page()))
    api.get("/names.translations").mock(return_value=httpx.Response(200, json=page()))
    api.get("").mock(return_value=httpx.Response(200, json=page()))
    assert (await client.resolve("xy")).status == "not_found"


async def test_404_is_an_error_not_a_miss(
    api: respx.MockRouter, client: RestCountriesClient
) -> None:
    # Docs: 404 = unknown endpoint or non-readable property, i.e. *our* request is wrong.
    # Treating it as "no match" would silently answer "not found" for every country.
    api.get("/names.common/Japan").mock(return_value=httpx.Response(404))
    with pytest.raises(UpstreamError, match="404"):
        await client.resolve("Japan")


async def test_name_search_requests_the_free_plan_maximum_page(
    api: respx.MockRouter, client: RestCountriesClient
) -> None:
    # Results are sorted alphabetically, so an exact match could sit past a small first page.
    api.get("/names.common/Deutschland").mock(return_value=httpx.Response(200, json=page()))
    route = api.get("/name").mock(return_value=httpx.Response(200, json=page(GERMANY)))
    await client.resolve("Deutschland")
    assert route.calls.last.request.url.params["limit"] == "100"


async def test_name_search_picks_exact_native_name(
    api: respx.MockRouter, client: RestCountriesClient
) -> None:
    api.get("/names.common/Deutschland").mock(return_value=httpx.Response(200, json=page()))
    api.get("/name").mock(return_value=httpx.Response(200, json=page(GERMANY)))
    res = await client.resolve("Deutschland")
    assert res.status == "found" and res.matched_by == "name_search"


async def test_exact_match_wins_over_substring_matches(
    api: respx.MockRouter, client: RestCountriesClient
) -> None:
    api.get("/names.common/india").mock(return_value=httpx.Response(200, json=page()))
    api.get("/name").mock(return_value=httpx.Response(200, json=page(BIOT, INDIA)))
    res = await client.resolve("india")
    assert res.status == "found" and res.country is not None
    assert res.country["names"]["common"] == "India"


async def test_ambiguous_name_returns_candidates_by_population(
    api: respx.MockRouter, client: RestCountriesClient
) -> None:
    north = make_country("North Korea", alpha_3="PRK", population=26000000)
    south = make_country("South Korea", alpha_3="KOR", population=51700000)
    api.get("/names.common/Korea").mock(return_value=httpx.Response(200, json=page()))
    api.get("/name").mock(return_value=httpx.Response(200, json=page(north, south)))
    res = await client.resolve("Korea")
    assert res.status == "ambiguous"
    assert res.candidates == ["South Korea", "North Korea"]


async def test_colloquially_ambiguous_name_is_not_auto_picked(
    api: respx.MockRouter, client: RestCountriesClient
) -> None:
    # Live v5 data: "Congo" is the Republic of the Congo's exact common name, but users asking
    # about "Congo" often mean the DRC - so we must ask rather than silently pick one.
    api.get("/names.common/Congo").mock(return_value=httpx.Response(200, json=page(ROC)))
    api.get("/name").mock(return_value=httpx.Response(200, json=page(ROC, DR_CONGO)))
    res = await client.resolve("congo")
    assert res.status == "ambiguous"
    # official names: "DRC" / "Congo" alone wouldn't tell the user which is which
    assert res.candidates == ["Democratic Republic of the Congo", "Republic of the Congo"]


async def test_ambiguity_labels_never_just_repeat_the_question(
    api: respx.MockRouter, client: RestCountriesClient
) -> None:
    # Live v5 data: the British Virgin Islands' *official* name is plain "Virgin Islands".
    bvi = make_country("British Virgin Islands", official="Virgin Islands", population=39000)
    usvi = make_country(
        "United States Virgin Islands",
        official="Virgin Islands of the United States",
        population=87000,
    )
    api.get("/name").mock(return_value=httpx.Response(200, json=page(bvi, usvi)))
    res = await client.resolve("Virgin Islands")
    assert res.status == "ambiguous"
    assert res.candidates == ["Virgin Islands of the United States", "British Virgin Islands"]


async def test_disambiguated_congo_resolves(
    api: respx.MockRouter, client: RestCountriesClient
) -> None:
    api.get(path__regex=r"/names\.common/.+").mock(return_value=httpx.Response(200, json=page()))
    api.get("/name").mock(return_value=httpx.Response(200, json=page(ROC, DR_CONGO)))
    res = await client.resolve("Republic of the Congo")
    assert res.status == "found" and res.country is not None
    assert res.country["codes"]["alpha_3"] == "COG"


async def test_translation_fallback(api: respx.MockRouter, client: RestCountriesClient) -> None:
    api.get("/names.common/Allemagne").mock(return_value=httpx.Response(200, json=page()))
    api.get("/name").mock(return_value=httpx.Response(200, json=page()))
    api.get("/names.translations").mock(return_value=httpx.Response(200, json=page(GERMANY)))
    res = await client.resolve("Allemagne")
    assert res.status == "found" and res.matched_by == "translation_search"


async def test_not_found_offers_did_you_mean(
    api: respx.MockRouter, client: RestCountriesClient
) -> None:
    api.get("/names.common/Germny").mock(return_value=httpx.Response(200, json=page()))
    api.get("/name").mock(return_value=httpx.Response(200, json=page()))
    api.get("/names.translations").mock(return_value=httpx.Response(200, json=page()))
    api.get("").mock(
        return_value=httpx.Response(
            200,
            json=page(
                {"names": {"common": "Germany"}, "codes": {"alpha_3": "DEU"}},
                {"names": {"common": "Gambia"}, "codes": {"alpha_3": "GMB"}},
            ),
        )
    )
    res = await client.resolve("Germny")
    assert res.status == "not_found"
    assert res.candidates[0] == "Germany"


async def test_results_are_cached(api: respx.MockRouter, client: RestCountriesClient) -> None:
    route = api.get("/names.common/Canada").mock(
        return_value=httpx.Response(200, json=page(CANADA))
    )
    await client.resolve("Canada")
    again = await client.resolve("  canada ")
    assert again.status == "found" and again.query == "  canada "
    assert route.call_count == 1


async def test_concurrent_lookups_are_single_flight(
    api: respx.MockRouter, client: RestCountriesClient
) -> None:
    async def slow(_: httpx.Request) -> httpx.Response:
        await asyncio.sleep(0.05)
        return httpx.Response(200, json=page(CANADA))

    route = api.get("/names.common/Canada").mock(side_effect=slow)
    results = await asyncio.gather(*(client.resolve("Canada") for _ in range(5)))
    assert all(r.status == "found" for r in results)
    assert route.call_count == 1


async def test_retries_transient_5xx(api: respx.MockRouter, client: RestCountriesClient) -> None:
    route = api.get("/names.common/Canada").mock(
        side_effect=[
            httpx.Response(503),
            httpx.Response(502),
            httpx.Response(200, json=page(CANADA)),
        ]
    )
    assert (await client.resolve("Canada")).status == "found"
    assert route.call_count == 3


async def test_retries_timeouts_then_raises(
    api: respx.MockRouter, client: RestCountriesClient
) -> None:
    route = api.get("/names.common/Canada").mock(side_effect=httpx.ReadTimeout("slow"))
    with pytest.raises(UpstreamError, match="unreachable"):
        await client.resolve("Canada")
    assert route.call_count == 3


async def test_rate_limit_honours_retry_after_and_raises(
    api: respx.MockRouter, client: RestCountriesClient
) -> None:
    route = api.get("/names.common/Canada").mock(
        return_value=httpx.Response(429, headers={"Retry-After": "0"})
    )
    with pytest.raises(UpstreamRateLimited):
        await client.resolve("Canada")
    assert route.call_count == 3


async def test_auth_error_is_not_retried(
    api: respx.MockRouter, client: RestCountriesClient
) -> None:
    route = api.get("/names.common/Canada").mock(
        return_value=httpx.Response(
            401, json={"errors": [{"code": "general.auth_key_missing", "message": "x"}]}
        )
    )
    with pytest.raises(UpstreamAuthError, match="auth_key_missing"):
        await client.resolve("Canada")
    assert route.call_count == 1


async def test_unexpected_payload_shape(api: respx.MockRouter, client: RestCountriesClient) -> None:
    api.get("/names.common/Canada").mock(
        return_value=httpx.Response(200, json={"success": False, "data": None})
    )
    with pytest.raises(UpstreamError, match="unexpected payload"):
        await client.resolve("Canada")


async def test_errors_are_not_cached(api: respx.MockRouter, client: RestCountriesClient) -> None:
    route = api.get("/names.common/Canada").mock(
        side_effect=[
            httpx.Response(500),
            httpx.Response(500),
            httpx.Response(500),
            httpx.Response(200, json=page(CANADA)),
        ]
    )
    with pytest.raises(UpstreamError):
        await client.resolve("Canada")
    assert (await client.resolve("Canada")).status == "found"
    assert route.call_count == 4


async def test_directory_degrades_gracefully(
    api: respx.MockRouter, client: RestCountriesClient
) -> None:
    api.get("").mock(return_value=httpx.Response(500))
    directory = await client.directory()
    assert directory.name_for("DEU") == "DEU"
    assert directory.suggest("Germny") == []


async def test_directory_paginates(api: respx.MockRouter, client: RestCountriesClient) -> None:
    route = api.get("").mock(
        side_effect=[
            httpx.Response(
                200,
                json=page({"names": {"common": "Germany"}, "codes": {"alpha_3": "DEU"}}, more=True),
            ),
            httpx.Response(
                200, json=page({"names": {"common": "France"}, "codes": {"alpha_3": "FRA"}})
            ),
        ]
    )
    directory = await client.directory()
    assert directory.name_for("FRA") == "France" and directory.name_for("deu") == "Germany"
    assert route.call_count == 2
    # The List endpoint is `/countries/v5` exactly: the live API 404s on a trailing slash
    # (`general.route_not_found`), which httpx adds when joining the base URL with "".
    assert route.calls.last.request.url.path == "/countries/v5"
    await client.directory()  # cached
    assert route.call_count == 2


async def test_ping(api: respx.MockRouter, client: RestCountriesClient) -> None:
    api.get("/codes.alpha_2/GB").mock(return_value=httpx.Response(200, json=page(CANADA)))
    assert await client.ping() is True
