"""HTTP layer: contract, status codes, guards and probes."""

import asyncio
from collections.abc import Iterator

import httpx
import pytest
import respx
from fastapi.testclient import TestClient

from app.agent.state import Intent
from app.core.config import Settings
from app.main import create_app
from app.tools.rest_countries import RestCountriesClient
from tests.conftest import BASE, FakeLLM, intent, mock_world

Q = "What is the population of Germany?"


def settings(**overrides: object) -> Settings:
    base = {
        "openai_api_key": "k",
        "restcountries_api_key": "k",
        "environment": "test",
        "log_format": "text",
        "log_level": "WARNING",
        "rate_limit_per_minute": 100,
    }
    return Settings(**{**base, **overrides})  # type: ignore[arg-type]


@pytest.fixture
def api_mock() -> Iterator[respx.MockRouter]:
    with respx.mock(base_url=BASE, assert_all_called=False) as router:
        mock_world(router)
        router.get("/codes.alpha_2/GB").mock(
            return_value=httpx.Response(200, json={"data": {"objects": []}})
        )
        yield router


def make_client(llm: FakeLLM, **overrides: object) -> TestClient:
    rc = RestCountriesClient(httpx.AsyncClient(base_url=BASE))
    return TestClient(create_app(settings(**overrides), llm=llm, client=rc))


def test_ask_success_contract(api_mock: respx.MockRouter) -> None:
    llm = FakeLLM({Q: intent(["Germany"], ["population"])}, answer="Germany has 83,491,249 people.")
    with make_client(llm) as http:
        res = http.post("/api/ask", json={"question": Q}, headers={"X-Request-ID": "abc123"})
    assert res.status_code == 200
    assert res.headers["X-Request-ID"] == "abc123"
    body = res.json()
    assert body["request_id"] == "abc123"
    assert body["status"] == "answered"
    assert body["answer"] == "Germany has 83,491,249 people."
    assert body["answer_source"] == "llm"
    assert body["countries"][0]["facts"]["population"] == {
        "value": 83491249,
        "display": "83,491,249",
    }
    assert body["requested_fields"] == ["population"]
    assert [t["node"] for t in body["trace"]][-1] == "verify_grounding"
    assert body["latency_ms"] >= 0


def test_invalid_input_is_422_with_answer(api_mock: respx.MockRouter) -> None:
    with make_client(FakeLLM()) as http:
        res = http.post("/api/ask", json={"question": "???"})
    assert res.status_code == 422
    assert res.json()["status"] == "invalid_input"


def test_schema_validation_error(api_mock: respx.MockRouter) -> None:
    with make_client(FakeLLM()) as http:
        res = http.post("/api/ask", json={"q": "nope"})
    assert res.status_code == 422
    assert res.json()["error"] == "invalid_request"


def test_dependency_outage_is_503(api_mock: respx.MockRouter) -> None:
    with make_client(FakeLLM(fail_intent=True)) as http:
        res = http.post("/api/ask", json={"question": Q})
    assert res.status_code == 503
    assert res.json()["status"] == "error"


def test_rate_limit(api_mock: respx.MockRouter) -> None:
    llm = FakeLLM({Q: intent(["Germany"], ["population"])}, answer="83,491,249")
    with make_client(llm, rate_limit_per_minute=2) as http:
        codes = [http.post("/api/ask", json={"question": Q}).status_code for _ in range(3)]
        assert http.get("/health").status_code == 200  # probes are never limited
    assert codes == [200, 200, 429]


def _ask_codes(http: TestClient, headers: list[dict[str, str]]) -> list[int]:
    return [http.post("/api/ask", json={"question": Q}, headers=h).status_code for h in headers]


def test_rate_limit_ignores_spoofed_forwarded_for(api_mock: respx.MockRouter) -> None:
    # Default: no proxy is trusted, so a caller can't mint a fresh bucket per request.
    llm = FakeLLM({Q: intent(["Germany"], ["population"])}, answer="83,491,249")
    spoofed = [{"X-Forwarded-For": f"10.0.0.{i}"} for i in range(3)]
    with make_client(llm, rate_limit_per_minute=2) as http:
        assert _ask_codes(http, spoofed) == [200, 200, 429]


def test_rate_limit_trusts_only_proxy_appended_forwarded_for(api_mock: respx.MockRouter) -> None:
    llm = FakeLLM({Q: intent(["Germany"], ["population"])}, answer="83,491,249")
    # One trusted proxy appends the real peer; whatever the caller put before it is ignored.
    same_client = [{"X-Forwarded-For": f"6.6.6.{i}, 1.2.3.4"} for i in range(3)]
    with make_client(llm, rate_limit_per_minute=2, trusted_proxy_hops=1) as http:
        assert _ask_codes(http, same_client) == [200, 200, 429]
        assert _ask_codes(http, [{"X-Forwarded-For": "5.6.7.8"}]) == [200]


def test_rate_limit_uses_configured_client_ip_header(api_mock: respx.MockRouter) -> None:
    llm = FakeLLM({Q: intent(["Germany"], ["population"])}, answer="83,491,249")
    with make_client(llm, rate_limit_per_minute=1, client_ip_header="CF-Connecting-IP") as http:
        codes = _ask_codes(
            http,
            [
                {"CF-Connecting-IP": "1.1.1.1", "X-Forwarded-For": "9.9.9.1"},
                {"CF-Connecting-IP": "1.1.1.1", "X-Forwarded-For": "9.9.9.2"},
                {"CF-Connecting-IP": "2.2.2.2"},
            ],
        )
    assert codes == [200, 429, 200]


def test_global_rate_limit_caps_all_clients(api_mock: respx.MockRouter) -> None:
    llm = FakeLLM({Q: intent(["Germany"], ["population"])}, answer="83,491,249")
    clients = [{"CF-Connecting-IP": f"3.3.3.{i}"} for i in range(3)]
    with make_client(
        llm, client_ip_header="CF-Connecting-IP", global_rate_limit_per_minute=2
    ) as http:
        codes = _ask_codes(http, clients)
        res = http.post("/api/ask", json={"question": Q}, headers=clients[0])
    assert codes == [200, 200, 503]  # overloaded, not the caller's fault
    assert res.json()["error"] == "overloaded" and "Retry-After" in res.headers


def test_ready_probe_result_is_cached() -> None:
    with respx.mock(base_url=BASE) as router:
        route = router.get("/codes.alpha_2/GB").mock(
            return_value=httpx.Response(200, json={"data": {"objects": []}})
        )
        with make_client(FakeLLM()) as http:
            assert all(http.get("/ready").status_code == 200 for _ in range(5))
    assert route.call_count == 1  # public probe can't be used to burn the upstream quota


def test_request_timeout_is_504(api_mock: respx.MockRouter) -> None:
    class SlowLLM(FakeLLM):
        async def identify_intent(self, question: str) -> Intent:
            await asyncio.sleep(1)
            return intent(["Germany"], ["population"])

    with make_client(SlowLLM(), request_timeout_s=0.1) as http:
        res = http.post("/api/ask", json={"question": Q})
    assert res.status_code == 504
    assert res.json()["error"] == "timeout"


def test_probes_info_metrics_and_ui(api_mock: respx.MockRouter) -> None:
    with make_client(FakeLLM()) as http:
        assert http.get("/health").json() == {"status": "ok"}
        assert http.get("/ready").json() == {"status": "ready", "restcountries": True}
        info = http.get("/api/info").json()
        assert "population" in info["supported_fields"] and info["model"]
        assert "country_agent_requests_total" in http.get("/metrics").text
        page = http.get("/")
        assert page.status_code == 200 and "Country Information Agent" in page.text
        assert page.headers["X-Content-Type-Options"] == "nosniff"


def test_ready_reports_degraded_upstream() -> None:
    with respx.mock(base_url=BASE) as router:
        router.get("/codes.alpha_2/GB").mock(return_value=httpx.Response(503))
        with make_client(FakeLLM()) as http:
            res = http.get("/ready")
    assert res.status_code == 503 and res.json()["restcountries"] is False


def test_unhandled_error_is_500_with_request_id(api_mock: respx.MockRouter) -> None:
    class BuggyLLM(FakeLLM):
        async def identify_intent(self, question: str) -> Intent:
            raise KeyError("bug")

    with make_client(BuggyLLM()) as http:
        res = http.post("/api/ask", json={"question": Q}, headers={"X-Request-ID": "req-42"})
    assert res.status_code == 500
    assert res.json() == {
        "request_id": "req-42",
        "error": "internal_error",
        "message": "Something went wrong. Please try again.",
    }
    assert res.headers["X-Request-ID"] == "req-42"
