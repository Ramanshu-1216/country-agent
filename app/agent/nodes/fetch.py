"""Step 2 - tool invocation: resolve every country against REST Countries, in parallel."""

import asyncio
import logging
from typing import Any

from app.agent.state import AgentState, CountryResult
from app.agent.tracing import NodeFn, traced
from app.core.errors import UpstreamAuthError, UpstreamError
from app.core.metrics import UPSTREAM_ERRORS
from app.tools.rest_countries import Resolution, RestCountriesClient, common_name

logger = logging.getLogger(__name__)


def make_fetch_countries(client: RestCountriesClient) -> NodeFn:
    @traced("fetch_countries")
    async def fetch_countries(state: AgentState) -> dict[str, Any]:
        mentions = state["intent"].countries
        # De-duplicate ("France vs france") while keeping order.
        unique = list({m.name.casefold(): m for m in mentions}.values())

        outcomes = await asyncio.gather(
            *(client.resolve(m.name) for m in unique), return_exceptions=True
        )

        results: list[CountryResult] = []
        records: list[dict[str, Any] | None] = []
        warnings: list[str] = []
        for mention, outcome in zip(unique, outcomes, strict=True):
            if isinstance(outcome, Resolution):
                results.append(_to_result(mention.mention, outcome))
                records.append(outcome.country if outcome.status == "found" else None)
                continue
            kind = "auth" if isinstance(outcome, UpstreamAuthError) else "unavailable"
            UPSTREAM_ERRORS.labels(dependency="restcountries", kind=kind).inc()
            if isinstance(outcome, UpstreamError):
                logger.error(
                    "country lookup failed", extra={"country": mention.name, "error": str(outcome)}
                )
            else:  # unexpected bug: log with traceback, don't leak details to the user
                logger.error("unexpected lookup failure", exc_info=outcome)
            results.append(CountryResult(query=mention.mention, status="error"))
            records.append(None)
            warnings.append(f"Lookup failed for {mention.mention}.")

        summary = ", ".join(f"{r.query}->{r.name or r.status}" for r in results)
        return {"results": results, "records": records, "warnings": warnings, "_detail": summary}

    return fetch_countries


def _to_result(query: str, res: Resolution) -> CountryResult:
    if res.status == "found" and res.country is not None:
        return CountryResult(
            query=query,
            status="found",
            name=common_name(res.country),
            matched_by=res.matched_by,
            flag_png=(res.country.get("flag") or {}).get("url_png"),
        )
    return CountryResult(query=query, status=res.status, candidates=res.candidates)
