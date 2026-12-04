# Country Information Agent

A LangGraph agent that answers natural-language questions about countries:

> *"What is the capital and population of Brazil?"* → **The capital of Brazil is Brasília, and its population is 214,211,951.**

Every fact in an answer comes from the [REST Countries API](https://restcountries.com). The LLM is used only to understand the question and to phrase the answer. It never supplies facts, and a deterministic check rejects any answer containing a number that isn't in the source data.

**Live demo:** https://country-agent-3pc5.onrender.com · **API docs:** https://country-agent-3pc5.onrender.com/docs

> Hosted on Render's free plan, which sleeps when idle: the first request after a pause can take 30–60 s while it wakes up.

---

## ⚠️ Note on the data source

The brief points at `https://restcountries.com/v3.1/name/{country}`. **That endpoint is no longer available.** Every v1–v4 request now returns:

```json
{"success": false, "data": null,
 "errors": [{"code": "countries.version_deprecated", "message": "This API version has been deprecated ... migrate to our new version (v5)."}]}
```

This service therefore uses the **REST Countries v5 API** (`https://api.restcountries.com/countries/v5`). It serves the same dataset with a new response shape and requires a free API key. The key is server-side configuration only; the service itself stays unauthenticated, as the brief requires. Isolating the API behind one client module (`app/tools/rest_countries.py`) and one mapping module (`app/tools/field_map.py`) is what made this a contained change.

---

## Architecture

```mermaid
flowchart TD
    Q([User question]) --> V[validate_input<br/><i>deterministic guards</i>]
    V -- invalid --> R[respond_directly<br/><i>deterministic message</i>]
    V --> I[identify_intent<br/><i>LLM · strict JSON schema</i>]
    I -- off-topic / no country / LLM down --> R
    I --> F[fetch_countries<br/><i>tool · parallel · cached · retried</i>]
    F --> E[extract_facts<br/><i>deterministic field mapping</i>]
    E -- nothing resolved --> R
    E --> S[synthesize_answer<br/><i>LLM sees extracted facts only</i>]
    S --> G[verify_grounding<br/><i>reject ungrounded numbers</i>]
    G --> A([Answer + facts + trace])
    R --> A
```

| Step | Node | LLM? | What it does |
|---|---|---|---|
| 0 | `validate_input` | – | Normalises whitespace/Unicode, strips control chars, enforces length; rejects empty or letter-less input before spending tokens. |
| 1 | `identify_intent` | ✅ | **Intent / field identification.** Structured output with a strict JSON schema: `is_country_question`, `countries[]` (typos fixed, abbreviations expanded), `fields[]` (an enum of 24 supported attributes) and `unsupported_requests[]` (e.g. "GDP"). |
| 2 | `fetch_countries` | – | **Tool invocation.** Resolves every country against REST Countries in parallel (see [name resolution](#name-resolution)). |
| 3 | `extract_facts` | – | Maps raw records to `{value, display}` facts with one extractor per field. Missing data is recorded as missing, never filled in. |
| 4 | `synthesize_answer` | ✅ | **Answer synthesis** from a compact evidence document of display strings. The raw API payload never reaches the LLM. |
| 5 | `verify_grounding` | – | Every number in the generated answer must appear in the evidence (or the question). If not, or if the LLM is down, the service returns a deterministic template answer instead. |

### Key design decisions

- **The LLM does language; code does facts.** The model interprets the question and phrases the answer. Field extraction is plain Python, so values are exact, testable and cheap.
- **A closed set of fields.** The intent schema constrains `fields` to an enum. Anything else ("GDP", "president") goes into `unsupported_requests`, and the answer says the data source doesn't cover it, rather than the model guessing.
- **Grounding is enforced, not just requested.** The prompt asks the model to copy figures exactly, and `verify_grounding` checks that it did. Population and area are where models most like to "helpfully" round ("about 84 million"), and that is exactly what the check catches.
- **Graceful degradation.** If the LLM fails at synthesis, the user still gets a correct structured answer. If REST Countries fails for one of several countries, the others are still answered (`status: partial`). Only an intent-extraction outage is a hard error, since the question can't be understood without it.
- **Clarify instead of guess.** Ambiguous names ("Congo", "Korea") return candidates and a question. Unknown names return "did you mean …" suggestions.
- **Dependency injection throughout.** Nodes depend on an `LLMService` protocol and a client instance, so the whole graph runs in tests with a fake LLM and a mocked HTTP API, and swapping LLM providers is a one-class change.

### Name resolution

`RestCountriesClient.resolve()` cascades from the most precise and cheapest lookup to the broadest:

1. **ISO code**: `codes.alpha_2/GB`, `codes.alpha_3/DEU`
2. **Exact common name**: `names.common/Japan`
3. **Name search** across common, official, alternate and native names: `name?q=Deutschland`
4. **Translation search**: `names.translations?q=Allemagne`

A search can match several records (searching "india" also matches *British Indian Ocean Territory*). The client auto-picks only an **exact** normalised match (case-, accent- and article-insensitive); otherwise it returns candidates ranked by population. **Found against the live API:** v5 stores the Republic of the Congo's common name as plain "Congo" (the DRC's is "DRC"), and "Virgin Islands" matches only the British ones exactly. A literal exact-match rule would silently answer "Brazzaville" to "What is the capital of Congo?". A short, explicit list of these colloquially ambiguous names skips the exact-match shortcut and asks, labelling the choices with their official names ("Democratic Republic of the Congo" / "Republic of the Congo"). It is a list on purpose: a generic substring rule would wrongly flag Guinea, Sudan, Niger or Dominica, which do resolve to the country the user means.

Unknown names get fuzzy "did you mean" suggestions from a lazily loaded in-memory index of all ~250 countries and territories, which is also used to turn border codes (`DEU`) into names (`Germany`).

---

## Production behaviour

| Concern | How it's handled |
|---|---|
| **Upstream failures** | `httpx` timeouts (6 s read, 3 s connect); up to 3 attempts with exponential backoff and jitter on timeouts, network errors, 5xx and 429; `Retry-After` honoured; 4xx never retried. A miss is a `200` with an empty list, so a `404` (unknown endpoint or property) is raised as an error rather than read as "country not found". Otherwise an API change would quietly turn every answer into "not found". Each failure maps to a typed error (`UpstreamAuthError`, `UpstreamRateLimited`, `UpstreamError`). |
| **Upstream rate limits** | REST Countries allows 20 requests per 10 s per key. A semaphore caps in-flight calls, the response cache absorbs repeats, and concurrent lookups of the same country share a single request. |
| **Caching** | Resolutions are cached for 6 h (population syncs upstream every 4 h); the country index for 24 h. Errors are never cached. In-memory by design, since the brief rules out a database. |
| **Payload size** | `response_fields_omit` drops translations, leaders, flag colours and similar fields, which shrinks each record substantially. |
| **LLM** | `temperature=0`, strict JSON schema, 20 s timeout, 2 SDK retries, output capped at 512 tokens. Provider errors become `LLMUnavailableError`, which drives the degradation paths above. |
| **Abuse and cost** | Input capped at 500 characters; at most 5 countries per question; per-IP rate limit (30 requests/min, `429`) plus a global backstop across all clients (300/min, `503` + `Retry-After`) that caps LLM spend even if per-IP limiting is evaded; 30 s end-to-end timeout (returns 504). |
| **Client IP behind a proxy** | The leftmost `X-Forwarded-For` entry is whatever the caller sent, so trusting it (e.g. `uvicorn --forwarded-allow-ips='*'`) lets anyone bypass a per-IP limit. uvicorn's proxy handling is off; the app reads either a header the edge *overwrites* (`CLIENT_IP_HEADER`, set to `CF-Connecting-IP` on Render, which sits behind Cloudflare) or the entry `TRUSTED_PROXY_HOPS` positions from the right, falling back to the TCP peer. |
| **Prompt injection** | User text is treated as data in both prompts; intent output is schema-constrained and then re-validated; the answer LLM sees only extracted facts; numeric claims are verified. |
| **Observability** | JSON logs with a request ID on every line (`X-Request-ID` is propagated); per-node timing in logs and in the response `trace`; Prometheus metrics at `/metrics` (requests by status, latency, per-node latency, grounding fallbacks, upstream errors); optional LangSmith tracing via environment variables. |
| **Health** | `/health` (liveness) and `/ready` (readiness; checks REST Countries). The readiness result is cached for 15 s and shared by concurrent probes, so the public endpoint can't be used to burn the upstream quota. |
| **Config** | Every setting comes from the environment via `pydantic-settings`. Missing secrets fail at startup, not on the first request. |
| **Container** | Multi-stage build, non-root user, `HEALTHCHECK`, graceful shutdown, app factory (`--factory`). |
| **Reproducible builds** | Dependencies are locked in `uv.lock`. The image installs exactly that set (`uv sync --frozen`), and CI fails if the lock is out of date with `pyproject.toml` (`uv sync --locked`). |

---

## API

### `POST /api/ask`

```bash
curl -s localhost:8000/api/ask -H 'content-type: application/json' \
  -d '{"question": "What is the capital and population of Brazil?"}'
```

```jsonc
{
  "request_id": "d41a3467c6a749cd",
  "status": "answered",            // answered | partial | needs_clarification | out_of_scope | invalid_input | error
  "answer": "The capital of Brazil is Brasília, and its population is 214,211,951.",
  "answer_source": "llm",          // llm (generated + verified) | template (deterministic) | system (guardrail)
  "countries": [{
    "query": "Brazil", "status": "found", "name": "Brazil", "matched_by": "exact_name",
    "facts": {
      "capital":    {"value": ["Brasília"], "display": "Brasília"},
      "population": {"value": 214211951,    "display": "214,211,951"}
    },
    "missing_fields": [], "candidates": [], "flag_png": "https://flags.restcountries.com/v5/w640/br.png"
  }],
  "requested_fields": ["capital", "population"],
  "unsupported_requests": [],
  "warnings": [],
  "trace": [{"node": "validate_input", "ms": 0.1, "detail": "ok"}, "..."],
  "latency_ms": 1432.5,
  "source": "REST Countries API v5 (restcountries.com)"
}
```

HTTP status codes: `200` (answered, partial, needs_clarification, out_of_scope), `422` (invalid input), `429` (rate limited), `503` (dependency down, or the service-wide limit was hit), `504` (timeout), `500` (bug; includes the `request_id`).

Other endpoints: `GET /` (web UI) · `GET /docs` (OpenAPI) · `GET /api/info` · `GET /health` · `GET /ready` · `GET /metrics`

**Supported fields:** official name, capital, population, currency, languages, region, subregion, continents, area, borders, time zones, calling code, internet TLD, driving side, flag, demonym, landlocked, UN membership, memberships (EU / NATO / G7 / G20 / BRICS / OPEC / Commonwealth …), government type, start of week, measurement system, coordinates, ISO codes.

---

## Running it

**Prerequisites:** Python 3.12+, an OpenAI API key, and a free [REST Countries API key](https://restcountries.com/sign-up).

```bash
cp .env.example .env          # add OPENAI_API_KEY and RESTCOUNTRIES_API_KEY
make install                  # uv sync (locked deps) (or: pip install -e ".[dev]")
make dev                      # http://localhost:8000
```

**Docker**

```bash
make docker-build && make docker-run
```

**Deploy (Render)**

`render.yaml` is a Render Blueprint. Click **New → Blueprint**, select the repo, and set the two API keys. Any Docker host works, including Railway, Fly.io and Cloud Run.

---

## Testing

```bash
make check     # ruff lint + format check, mypy --strict, pytest
make eval      # end-to-end evals against real OpenAI + REST Countries
python -m evals.run_evals --base-url https://<your-deployment>   # evals against a deployment
```

- **Unit and integration tests** (74, no network):
  - The HTTP client: the resolution cascade, ambiguity, caching, single-flight lookups, retries, 429 and `Retry-After`, auth errors and malformed payloads.
  - Every field extractor, the grounding check and the template answers.
  - The full graph with a fake LLM: every route and degradation path.
  - The HTTP layer: response contract, status codes, per-IP and global rate limiting (including spoofed `X-Forwarded-For`), timeouts, probes and request IDs.
  - The OpenAI wire format: strict schema, temperature, error mapping.
- **Evals** (`evals/questions.yaml`, 23 cases, all passing both in-process against the live APIs and against the Render deployment): the brief's three examples, multiple countries, borders, typos, abbreviations, native names, ISO codes, ambiguous ("Congo", "Virgin Islands") and unknown countries, a follow-up after clarifying, unsupported fields, out-of-scope requests, prompt injection and invalid input. The runner exits non-zero on any failure, so it can gate a deploy.
- **Verified on the deployment:** requests carrying a different forged `X-Forwarded-For` each are still counted as one client and get `429` at the limit; a forged `CF-Connecting-IP` is rejected by Cloudflare (`403`) before it reaches the app.

---

## Project layout

```
app/
├── agent/
│   ├── graph.py          # LangGraph wiring + routing
│   ├── state.py          # typed state + LLM output schema
│   ├── nodes/            # one module per node
│   ├── llm.py            # LLMService protocol + OpenAI implementation
│   ├── prompts.py        # versioned prompts
│   ├── rendering.py      # evidence, template answers, grounding check
│   └── tracing.py        # per-node timing/logging/metrics
├── tools/
│   ├── rest_countries.py # HTTP client + name resolution
│   └── field_map.py      # record → facts (the grounding boundary)
├── api/                  # routes, schemas, middleware
├── core/                 # config, logging, errors, metrics
├── static/index.html     # minimal web UI
└── main.py               # app factory + lifespan
tests/  evals/  Dockerfile  render.yaml  .github/workflows/ci.yml
```

---

## Known limitations and trade-offs

- **The answers are only as good as the source.** Facts are whatever REST Countries returns. The service won't correct an outdated figure, and it can't answer anything outside the dataset (GDP, leaders on the free plan, history).
- **Intent extraction depends on the LLM.** If OpenAI is down, questions can't be parsed (`503`). A keyword-based fallback parser could cover simple cases at the cost of more code to maintain.
- **The grounding check covers numbers, not names.** It catches invented, rounded or injected figures ("84 million", "1 billion"); small counts (≤ 20) are allowed so the model can say "3 languages". It doesn't prove that every name in the answer came from the evidence; that relies on the prompt, the facts-only evidence and `temperature=0`. A stricter option is to always return the template answer and use the LLM only for intent.
- **Two LLM calls per answer.** Synthesis adds about 0.5–1.5 s and some cost, in exchange for natural answers. For single-fact questions the template answer is already good, so synthesis could be skipped there.
- **State is per process.** The cache and the rate limiters live in memory, so with N replicas each has its own cache and the effective limits are N × the configured values. In production both would move to Redis (ruled out here by the "no database" constraint).
- **Upstream quota.** The free REST Countries plan allows **1,000 requests a month** (then a short grace period, then `403` until the monthly reset) and 20 requests per 10 s. A known country costs 1 request; a typo or alternate name up to 4, plus 3 to load the country index (cached 24 h). The 6-hour cache absorbs repeats, but on a host that sleeps when idle the cache is lost on every wake-up. Real traffic would need a paid plan, or a periodic snapshot of the ~250 records (3 requests) with all lookups done locally. Free accounts are also disabled if more than 15% of a month's requests fail with 4xx, which is why the client never retries a 4xx and treats a `404` as a bug.
- **Free-tier hosting** sleeps when idle, so the first request after a pause can take 30–60 s.
- **`/metrics` is public.** Fine for a demo; in production it would be scraped over a private network or behind the ingress, not exposed to the internet.
- **Ambiguity list is curated.** "Congo" and "Virgin Islands" are handled explicitly; another colloquially ambiguous name that the dataset happens to map to one record would be answered for that record until it's added to the list.
- **Corporate proxies.** `langchain-openai` installs its own HTTP transport, which disables automatic `HTTPS_PROXY` detection. Behind a proxy, set `LANGCHAIN_OPENAI_TCP_KEEPALIVE=0`.

### What I'd add next

Redis for a shared cache and rate limiter · a circuit breaker on REST Countries · streaming responses (SSE) · a skip-synthesis path for single-fact questions · evals in CI against a staging deployment · OpenTelemetry tracing · per-key API auth if the service became public.
