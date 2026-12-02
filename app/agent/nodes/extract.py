"""Step 3 - deterministic fact extraction (no LLM). The grounding boundary of the system."""

from typing import Any

from app.agent.state import AgentState, FactOut, Status
from app.agent.tracing import NodeFn, traced
from app.tools import field_map
from app.tools.rest_countries import CountryDirectory, RestCountriesClient


def make_extract_facts(client: RestCountriesClient) -> NodeFn:
    @traced("extract_facts")
    async def extract_facts(state: AgentState) -> dict[str, Any]:
        fields = state.get("fields", [])
        directory = await client.directory() if "borders" in fields else CountryDirectory()

        results = []
        for result, record in zip(state["results"], state.get("records", []), strict=True):
            if record is None:
                results.append(result)
                continue
            facts, missing = field_map.extract(record, fields, directory)
            results.append(
                result.model_copy(
                    update={
                        "facts": {
                            k: FactOut(value=f.value, display=f.display) for k, f in facts.items()
                        },
                        "missing_fields": missing,
                    }
                )
            )

        status = _overall_status(results, state["intent"].unsupported_requests)
        n_facts = sum(len(r.facts) for r in results)
        return {
            "results": results,
            "status": status,
            "_detail": f"{n_facts} facts, status={status}",
        }

    return extract_facts


def _overall_status(results: list[Any], unsupported: list[str]) -> Status:
    found = [r for r in results if r.status == "found"]
    if not found:
        return "error" if all(r.status == "error" for r in results) else "needs_clarification"
    complete = len(found) == len(results) and not any(r.missing_fields for r in found)
    has_facts = any(r.facts for r in found)
    if complete and not unsupported:
        return "answered"
    return "partial" if has_facts else "needs_clarification"
