"""Run the end-to-end evaluation set against a deployed instance or the in-process app.

    python -m evals.run_evals                                   # in-process (needs .env keys)
    python -m evals.run_evals --base-url https://my-app.onrender.com

Exit code is non-zero if any case fails, so this can gate a deploy in CI.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
import time
from contextlib import AsyncExitStack
from pathlib import Path
from typing import Any

import httpx
import yaml

CASES = Path(__file__).parent / "questions.yaml"


def check(case: dict[str, Any], body: dict[str, Any]) -> list[str]:
    problems: list[str] = []
    answer = str(body.get("answer", "")).casefold()

    if (want := case.get("status")) and body.get("status") != want:
        problems.append(f"status {body.get('status')!r} != {want!r}")

    found = {c["name"] for c in body.get("countries", []) if c.get("status") == "found"}
    if (want_countries := case.get("countries")) and set(want_countries) != found:
        problems.append(f"countries {sorted(found)} != {sorted(want_countries)}")

    for field in case.get("fields", []):
        for c in body.get("countries", []):
            if c.get("status") == "found" and field not in c.get("facts", {}):
                problems.append(f"{c['name']}: missing fact {field!r}")

    problems += [
        f"answer lacks {s!r}" for s in case.get("contains", []) if s.casefold() not in answer
    ]
    problems += [
        f"answer contains {s!r}" for s in case.get("not_contains", []) if s.casefold() in answer
    ]

    if case.get("unsupported") and not body.get("unsupported_requests"):
        problems.append("expected an unsupported request to be flagged")
    return problems


async def run(base_url: str | None) -> int:
    cases = yaml.safe_load(CASES.read_text(encoding="utf-8"))

    async with AsyncExitStack() as stack:
        if base_url:
            http = httpx.AsyncClient(base_url=base_url, timeout=60)
        else:
            from app.main import create_app

            app = create_app()
            await stack.enter_async_context(app.router.lifespan_context(app))
            http = httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app), base_url="http://eval", timeout=60
            )
        await stack.enter_async_context(http)
        results = await _run_cases(http, cases)

    passed = sum(r["ok"] for r in results)
    print(f"\n{passed}/{len(results)} passed")
    out = Path(__file__).parent / "results"
    out.mkdir(exist_ok=True)
    (out / "latest.json").write_text(
        json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return 0 if passed == len(results) else 1


async def _run_cases(http: httpx.AsyncClient, cases: list[dict[str, Any]]) -> list[dict[str, Any]]:
    results = []
    for case in cases:
        started = time.perf_counter()
        res = await http.post("/api/ask", json={"question": case["question"]})
        ms = (time.perf_counter() - started) * 1000
        body = res.json()
        problems = check(case, body) if "answer" in body else [f"HTTP {res.status_code}: {body}"]
        results.append(
            {
                "id": case["id"],
                "ok": not problems,
                "ms": round(ms),
                "problems": problems,
                "status": body.get("status"),
                "answer_source": body.get("answer_source"),
                "answer": body.get("answer"),
            }
        )
        mark = "PASS" if not problems else "FAIL"
        print(
            f"{mark}  {case['id']:<28} {ms:6.0f} ms  {body.get('status', '-'):<20} {'; '.join(problems)}"
        )
        await asyncio.sleep(0.6)  # stay well under the upstream rate limit (20 req / 10 s)
    return results


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--base-url", help="URL of a running instance (default: in-process app)")
    args = parser.parse_args()
    sys.exit(asyncio.run(run(args.base_url)))


if __name__ == "__main__":
    main()
