"""Async client for the REST Countries v5 API.

Responsibilities
----------------
* Talk HTTP: auth header, timeouts, bounded concurrency, retries with backoff that honour
  `Retry-After`, and mapping of status codes onto typed errors.
* Resolve a free-text country mention to exactly one record - or say clearly that it is
  ambiguous / unknown. Resolution is a cascade from cheapest + most precise to broadest:

    1. ISO code       (`codes.alpha_2/{X}` or `codes.alpha_3/{X}`)   e.g. "JP", "DEU"
    2. Exact name     (`names.common/{name}`)                         e.g. "Japan"
    3. Name search    (`name?q=` - common/official/alternate/native)  e.g. "Deutschland"
    4. Translations   (`names.translations?q=`)                       e.g. "Allemagne"

  Search steps can return several records ("Congo", "Korea"); we only auto-pick when one is an
  exact (normalised) name match, otherwise we return the candidates so the agent can ask.
* Cache resolutions (TTL) and de-duplicate concurrent lookups of the same name.

Notes
-----
v1-v4 of this API (including the v3.1 endpoint in the original brief) now return
`countries.version_deprecated`; v5 requires a bearer key and returns `{"data": {"objects": []}}`.
"""

from __future__ import annotations

import asyncio
import difflib
import logging
import re
import time
import unicodedata
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, Literal
from urllib.parse import quote

import httpx
from cachetools import TTLCache
from tenacity import (
    AsyncRetrying,
    RetryCallState,
    retry_if_exception,
    stop_after_attempt,
    wait_exponential_jitter,
)

from app.core.errors import UpstreamAuthError, UpstreamError, UpstreamRateLimited

logger = logging.getLogger(__name__)

Country = dict[str, Any]
ResolutionStatus = Literal["found", "not_found", "ambiguous"]

# Heavy branches we never use; trimming them cuts the payload substantially.
_OMIT_FIELDS = "names.translations,leaders,flag.colors,assets,postal_code,descriptions"
_CODE_RE = re.compile(r"^[A-Za-z]{2,3}$")
_MAX_CANDIDATES = 6
# Search results come back sorted by common name, not relevance; ask for the free plan's maximum
# page so an exact match can't hide past the first page.
_SEARCH_LIMIT = "100"

# Short names that the dataset maps to exactly one record, but that people routinely use for
# more than one country. Live v5 data: "Congo" is the Republic of the Congo's common name (the
# DRC's is "DRC"), and "Virgin Islands" resolves to the British ones only. For these we skip the
# exact-name shortcut and ask, listing official names so the choices are self-explanatory.
# Kept as an explicit list on purpose: generic substring rules would wrongly flag "Guinea",
# "Sudan", "Niger", "Dominica", ... which do resolve to the country the user means.
_COLLOQUIALLY_AMBIGUOUS = frozenset({"congo", "virgin islands"})


# --------------------------------------------------------------------------------------------
# Result types
# --------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class Resolution:
    query: str
    status: ResolutionStatus
    country: Country | None = None
    matched_by: str | None = None
    candidates: list[str] = field(default_factory=list)  # ambiguous matches or "did you mean"


@dataclass(frozen=True)
class CountryDirectory:
    """Lightweight in-memory index of all countries (names + alpha-3 codes).

    Used for alpha-3 -> name lookups (borders) and "did you mean" suggestions. Loaded lazily
    and refreshed on a TTL; if loading fails the agent still works, just without those extras.
    """

    names_by_alpha3: dict[str, str] = field(default_factory=dict)
    searchable: dict[str, str] = field(default_factory=dict)  # normalised alias -> common name

    def name_for(self, alpha3: str) -> str:
        return self.names_by_alpha3.get(alpha3.upper(), alpha3)

    def suggest(self, query: str, limit: int = 3) -> list[str]:
        hits = difflib.get_close_matches(
            normalise(query), self.searchable, n=limit * 2, cutoff=0.75
        )
        out: list[str] = []
        for hit in hits:
            name = self.searchable[hit]
            if name not in out:
                out.append(name)
        return out[:limit]


# --------------------------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------------------------
def normalise(text: str) -> str:
    """Case-, accent- and whitespace-insensitive form used for exact-name comparison."""
    text = unicodedata.normalize("NFKD", text)
    text = "".join(ch for ch in text if not unicodedata.combining(ch))
    text = re.sub(r"[^\w\s]", " ", text.casefold())
    text = re.sub(r"\s+", " ", text).strip()
    return text.removeprefix("the ")


def all_names(country: Country) -> set[str]:
    names = country.get("names") or {}
    found = {names.get("common", ""), names.get("official", "")}
    found.update(names.get("alternates") or [])
    for native in (names.get("native") or {}).values():
        found.update({native.get("common", ""), native.get("official", "")})
    return {normalise(n) for n in found if n}


def common_name(country: Country) -> str:
    return str((country.get("names") or {}).get("common", "Unknown"))


def _distinguishing_name(query: str) -> Callable[[Country], str]:
    """Label for a clarification choice: the official name ("Republic of the Congo" beats
    "Congo" / "DRC"), unless that just repeats the user's words - the British Virgin Islands'
    official name is plain "Virgin Islands" - in which case the common name is clearer."""

    def label(country: Country) -> str:
        official = str((country.get("names") or {}).get("official") or "")
        if official and normalise(official) != normalise(query):
            return official
        return common_name(country)

    return label


class _RetryableStatus(Exception):
    def __init__(self, response: httpx.Response) -> None:
        super().__init__(f"retryable status {response.status_code}")
        self.response = response


def _is_retryable(exc: BaseException) -> bool:
    return isinstance(exc, (_RetryableStatus, httpx.TimeoutException, httpx.TransportError))


def _wait(state: RetryCallState) -> float:
    """Exponential backoff with jitter, but never sooner than the server's Retry-After."""
    backoff = wait_exponential_jitter(multiplier=0.3, max=4.0)(state)
    exc = state.outcome.exception() if state.outcome else None
    if isinstance(exc, _RetryableStatus):
        retry_after = exc.response.headers.get("Retry-After", "")
        if retry_after.isdigit():
            return min(max(backoff, float(retry_after)), 10.0)
    return backoff


# --------------------------------------------------------------------------------------------
# Client
# --------------------------------------------------------------------------------------------
class RestCountriesClient:
    def __init__(
        self,
        http: httpx.AsyncClient,
        *,
        max_attempts: int = 3,
        max_concurrency: int = 4,
        cache_ttl_s: int = 6 * 3600,
        cache_size: int = 512,
        directory_ttl_s: int = 24 * 3600,
    ) -> None:
        self._http = http
        self._max_attempts = max_attempts
        self._semaphore = asyncio.Semaphore(max_concurrency)
        self._cache: TTLCache[str, Resolution] = TTLCache(maxsize=cache_size, ttl=cache_ttl_s)
        self._inflight: dict[str, asyncio.Future[Resolution]] = {}
        self._directory: CountryDirectory | None = None
        self._directory_loaded_at = 0.0
        self._directory_ttl_s = directory_ttl_s
        self._directory_lock = asyncio.Lock()
        # The List endpoint is the base URL itself. Joining the base with "" would give a trailing
        # slash, which the API rejects with 404 `general.route_not_found`, so use it absolute.
        self._list_url = str(http.base_url).rstrip("/")
        self._ping_result: tuple[float, bool] | None = None
        self._ping_lock = asyncio.Lock()

    @classmethod
    def create(
        cls, *, base_url: str, api_key: str, timeout_s: float, **kwargs: Any
    ) -> RestCountriesClient:
        http = httpx.AsyncClient(
            base_url=base_url.rstrip("/"),
            headers={
                "Authorization": f"Bearer {api_key}",
                "Accept": "application/json",
                "User-Agent": "country-agent/1.0",
            },
            timeout=httpx.Timeout(timeout_s, connect=min(timeout_s, 3.0)),
            limits=httpx.Limits(max_connections=20, max_keepalive_connections=10),
        )
        return cls(http, **kwargs)

    async def aclose(self) -> None:
        await self._http.aclose()

    # -- public API ------------------------------------------------------------------------
    async def resolve(self, query: str) -> Resolution:
        """Resolve a country mention to one record. Cached + single-flight per name."""
        key = normalise(query)
        if not key:
            return Resolution(query=query, status="not_found")
        if (cached := self._cache.get(key)) is not None:
            return Resolution(
                query, cached.status, cached.country, cached.matched_by, cached.candidates
            )
        if (pending := self._inflight.get(key)) is not None:
            return await asyncio.shield(pending)

        future: asyncio.Future[Resolution] = asyncio.get_running_loop().create_future()
        self._inflight[key] = future
        try:
            result = await self._resolve_uncached(query)
            self._cache[key] = result
            future.set_result(result)
            return result
        except BaseException as exc:
            future.set_exception(exc)
            future.exception()  # mark retrieved so asyncio doesn't warn if nobody awaits it
            raise
        finally:
            self._inflight.pop(key, None)

    async def directory(self) -> CountryDirectory:
        """Return the country index, loading/refreshing it if stale. Never raises."""
        fresh = time.monotonic() - self._directory_loaded_at < self._directory_ttl_s
        if self._directory is not None and fresh:
            return self._directory
        async with self._directory_lock:
            if (
                self._directory is not None
                and time.monotonic() - self._directory_loaded_at < self._directory_ttl_s
            ):
                return self._directory
            try:
                self._directory = await self._load_directory()
                self._directory_loaded_at = time.monotonic()
            except UpstreamError:
                logger.warning(
                    "country directory unavailable; continuing without it", exc_info=True
                )
                if self._directory is None:
                    return CountryDirectory()
            return self._directory

    async def ping(self, max_age_s: float = 0.0) -> bool:
        """Cheap upstream health probe (used by /ready).

        The result is reused for `max_age_s`, and concurrent probes share one call: /ready is
        public, and every uncached hit would spend the shared upstream quota (20 req / 10 s).
        """
        async with self._ping_lock:
            if self._ping_result and time.monotonic() - self._ping_result[0] < max_age_s:
                return self._ping_result[1]
            try:
                await self._get("/codes.alpha_2/GB", {"response_fields": "names.common"})
                ok = True
            except UpstreamError:
                ok = False
            self._ping_result = (time.monotonic(), ok)
            return ok

    # -- resolution cascade ----------------------------------------------------------------
    async def _resolve_uncached(self, query: str) -> Resolution:
        q = query.strip()

        if _CODE_RE.match(q):
            prop = "codes.alpha_2" if len(q) == 2 else "codes.alpha_3"
            objects = await self._get(f"/{prop}/{quote(q.upper(), safe='')}")
            if objects:
                return Resolution(query, "found", objects[0], "iso_code")

        if normalise(q) in _COLLOQUIALLY_AMBIGUOUS:
            objects = await self._get("/name", {"q": q, "limit": _SEARCH_LIMIT})
            if len(objects) > 1:
                return self._ambiguous(query, objects, label=_distinguishing_name(q))

        objects = await self._get(f"/names.common/{quote(q, safe='')}")
        if objects:
            return Resolution(query, "found", objects[0], "exact_name")

        for path, label in (
            ("/name", "name_search"),
            ("/names.translations", "translation_search"),
        ):
            objects = await self._get(path, {"q": q, "limit": _SEARCH_LIMIT})
            if objects:
                return self._pick(query, objects, label)

        suggestions = (await self.directory()).suggest(q)
        return Resolution(query, "not_found", candidates=suggestions)

    @staticmethod
    def _pick(query: str, objects: list[Country], matched_by: str) -> Resolution:
        target = normalise(query)
        exact = [c for c in objects if target in all_names(c)]
        if len(exact) == 1:
            return Resolution(query, "found", exact[0], matched_by)
        if len(objects) == 1:
            return Resolution(query, "found", objects[0], matched_by)
        return RestCountriesClient._ambiguous(query, exact or objects)

    @staticmethod
    def _ambiguous(
        query: str, pool: list[Country], label: Callable[[Country], str] = common_name
    ) -> Resolution:
        """Candidates, most populous first (the likeliest intent leads the list)."""
        ranked = sorted(pool, key=lambda c: c.get("population") or 0, reverse=True)
        return Resolution(
            query, "ambiguous", candidates=[label(c) for c in ranked[:_MAX_CANDIDATES]]
        )

    async def _load_directory(self) -> CountryDirectory:
        fields = "names.common,names.official,names.alternates,codes.alpha_3"
        names_by_alpha3: dict[str, str] = {}
        searchable: dict[str, str] = {}
        offset = 0
        while True:
            objects, more = await self._get_page(
                self._list_url, {"limit": "100", "offset": str(offset), "response_fields": fields}
            )
            for c in objects:
                name = common_name(c)
                alpha3 = (c.get("codes") or {}).get("alpha_3")
                if alpha3:
                    names_by_alpha3[alpha3] = name
                for alias in all_names(c):
                    searchable.setdefault(alias, name)
            if not more or not objects or offset > 1000:
                break
            offset += 100
        logger.info("country directory loaded", extra={"countries": len(names_by_alpha3)})
        return CountryDirectory(names_by_alpha3, searchable)

    # -- HTTP ------------------------------------------------------------------------------
    async def _get(self, path: str, params: dict[str, str] | None = None) -> list[Country]:
        objects, _ = await self._get_page(path, params)
        return objects

    async def _get_page(
        self, path: str, params: dict[str, str] | None = None
    ) -> tuple[list[Country], bool]:
        query = {"response_fields_omit": _OMIT_FIELDS, **(params or {})}
        if "response_fields" in query:
            query.pop("response_fields_omit")

        try:
            async for attempt in AsyncRetrying(
                stop=stop_after_attempt(self._max_attempts),
                wait=_wait,
                retry=retry_if_exception(_is_retryable),
                reraise=True,
            ):
                with attempt:
                    started = time.perf_counter()
                    async with self._semaphore:
                        response = await self._http.get(path, params=query)
                    logger.debug(
                        "restcountries call",
                        extra={
                            "path": path,
                            "status": response.status_code,
                            "ms": round((time.perf_counter() - started) * 1000, 1),
                            "attempt": attempt.retry_state.attempt_number,
                        },
                    )
                    if response.status_code == 429 or response.status_code >= 500:
                        raise _RetryableStatus(response)
        except _RetryableStatus as exc:
            if exc.response.status_code == 429:
                raise UpstreamRateLimited("REST Countries rate limit exceeded") from exc
            raise UpstreamError(f"REST Countries returned {exc.response.status_code}") from exc
        except (httpx.TimeoutException, httpx.TransportError) as exc:
            raise UpstreamError(f"REST Countries unreachable: {type(exc).__name__}") from exc

        status = response.status_code
        # A miss is 200 with an empty list. 404 means the endpoint or property itself is
        # unknown (our bug, or an API change), so it must surface, not read as "no match".
        if status in (401, 403):
            raise UpstreamAuthError(
                f"REST Countries rejected the request ({status}): {_error_code(response)}"
            )
        if status == 410:
            raise UpstreamError("REST Countries API version is no longer active (410)")
        if status >= 400:
            # 400 / 404 = we built a bad request: a bug on our side, surface it loudly. (Free
            # accounts are disabled if >15% of a month's requests fail, so never retry these.)
            raise UpstreamError(f"REST Countries returned {status}: {_error_code(response)}")

        try:
            data = response.json()["data"]
            objects = data.get("objects") or []
            more = bool((data.get("meta") or {}).get("more", False))
        except (ValueError, KeyError, TypeError, AttributeError) as exc:
            raise UpstreamError("REST Countries returned an unexpected payload shape") from exc
        if not isinstance(objects, list):
            raise UpstreamError("REST Countries returned an unexpected payload shape")
        return objects, more


def _error_code(response: httpx.Response) -> str:
    try:
        return str(response.json()["errors"][0]["code"])
    except Exception:
        return "unknown"
