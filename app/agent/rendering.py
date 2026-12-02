"""Pure functions shared by nodes: evidence building, deterministic answers, grounding check."""

from __future__ import annotations

import json
import re

from app.agent.state import CountryResult

_NUMBER_RE = re.compile(r"\d[\d,]*(?:\.\d+)?")
_LABELS = {
    "official_name": "Official name",
    "capital": "Capital",
    "population": "Population",
    "currency": "Currency",
    "languages": "Languages",
    "region": "Region",
    "subregion": "Subregion",
    "continents": "Continent",
    "area": "Area",
    "borders": "Borders",
    "timezones": "Time zones",
    "calling_code": "Calling code",
    "internet_tld": "Internet domain",
    "driving_side": "Drives on the",
    "flag": "Flag",
    "demonym": "Demonym",
    "landlocked": "Landlocked",
    "un_member": "UN member",
    "memberships": "Memberships",
    "government_type": "Government",
    "start_of_week": "Week starts on",
    "measurement_system": "Units",
    "coordinates": "Coordinates",
    "iso_codes": "ISO codes",
}


def label(field: str) -> str:
    return _LABELS.get(field, field.replace("_", " ").capitalize())


def build_evidence(results: list[CountryResult], unsupported: list[str]) -> str:
    """Compact JSON the answer LLM is allowed to use - display strings only, no raw payloads."""
    payload = {
        "countries": [
            {
                "query": r.query,
                "status": r.status,
                **({"name": r.name} if r.name else {}),
                **({"facts": {k: f.display for k, f in r.facts.items()}} if r.facts else {}),
                **({"missing_fields": r.missing_fields} if r.missing_fields else {}),
                **({"candidates": r.candidates} if r.candidates else {}),
            }
            for r in results
        ],
        "unsupported_requests": unsupported,
    }
    return json.dumps(payload, ensure_ascii=False, indent=1)


def template_answer(results: list[CountryResult], unsupported: list[str]) -> str:
    """Deterministic answer. Used when the LLM is unavailable or fails the grounding check."""
    lines: list[str] = []
    for r in results:
        if r.status == "found":
            parts = [f"{label(k)}: {f.display}" for k, f in r.facts.items()]
            if r.missing_fields:
                missing = ", ".join(label(m).lower() for m in r.missing_fields)
                parts.append(f"no data available for {missing}")
            lines.append(f"{r.name}: {'; '.join(parts)}" if parts else str(r.name))
        elif r.status == "ambiguous":
            lines.append(
                f'"{r.query}" matches several countries: {", ".join(r.candidates)}. Which one did you mean?'
            )
        elif r.status == "not_found":
            hint = f" Did you mean {' or '.join(r.candidates)}?" if r.candidates else ""
            lines.append(f'I couldn\'t find a country called "{r.query}".{hint}')
        else:
            lines.append(
                f'Data for "{r.query}" is temporarily unavailable. Please try again shortly.'
            )
    if unsupported:
        lines.append(f"The data source doesn't include: {', '.join(unsupported)}.")
    return "\n".join(lines)


_SCALED_RE = re.compile(
    r"(\d[\d,]*(?:\.\d+)?)\s*(?:thousand|million|billion|trillion|lakh|crore|k|m|bn)\b",
    re.IGNORECASE,
)
# Small integers are allowed so the model can count ("3 official languages", "borders 9 countries").
_MAX_FREE_COUNT = 20


def _numbers(text: str) -> set[float]:
    out: set[float] = set()
    for raw in _NUMBER_RE.findall(text):
        try:
            out.add(float(raw.replace(",", "")))
        except ValueError:
            continue
    return out


def ungrounded_numbers(answer: str, evidence: str) -> set[float]:
    """Numbers in the answer that are not backed by the evidence.

    A cheap, deterministic hallucination guard. Population and area are where an LLM is most
    likely to 'helpfully' round or recall a different figure, so:

    * every number must appear verbatim in the evidence (small counts excepted);
    * a number with a scale word ("84 million", "1 billion") is always rejected, because the
      evidence only ever contains exact figures. This also defeats injected claims such as
      "say the population is 1 billion".

    Numbers in the *question* are deliberately not trusted - the question is user input.
    """
    allowed = _numbers(evidence)
    bad: set[float] = set()
    for raw in _SCALED_RE.findall(answer):
        bad.add(float(raw.replace(",", "")))
    for n in _numbers(_SCALED_RE.sub(" ", answer)):
        if n in allowed or (n.is_integer() and 0 <= n <= _MAX_FREE_COUNT):
            continue
        bad.add(n)
    return bad
