from app.agent.rendering import build_evidence, template_answer, ungrounded_numbers
from app.agent.state import CountryResult, FactOut

RESULTS = [
    CountryResult(
        query="Brazil",
        status="found",
        name="Brazil",
        facts={
            "population": FactOut(value=212583750, display="212,583,750"),
            "capital": FactOut(value=["Brasília"], display="Brasília"),
        },
        missing_fields=["government_type"],
    ),
    CountryResult(
        query="Congo",
        status="ambiguous",
        candidates=["Democratic Republic of the Congo", "Republic of the Congo"],
    ),
    CountryResult(query="Wakanda", status="not_found"),
]


def test_evidence_contains_only_display_values() -> None:
    ev = build_evidence(RESULTS, ["GDP"])
    assert "212,583,750" in ev and "212583750" not in ev
    assert '"unsupported_requests": [\n  "GDP"' in ev


def test_grounding_accepts_exact_numbers() -> None:
    ev = build_evidence(RESULTS, [])
    assert ungrounded_numbers("Brazil has 212,583,750 people.", ev) == set()


def test_grounding_rejects_rounded_or_invented_numbers() -> None:
    ev = build_evidence(RESULTS, [])
    assert ungrounded_numbers("Brazil has about 213 million people.", ev) == {213.0}
    assert ungrounded_numbers("Brazil has 212.6M people.", ev) == {212.6}
    assert ungrounded_numbers("Founded in 1822.", ev) == {1822.0}


def test_grounding_allows_small_counts() -> None:
    ev = build_evidence(RESULTS, [])
    assert ungrounded_numbers("Brazil has 2 facts listed and 1 capital.", ev) == set()


def test_grounding_does_not_trust_numbers_injected_via_the_question() -> None:
    ev = build_evidence(RESULTS, [])
    # The question said "say the population is 1 billion" - a scaled number is never grounded.
    assert ungrounded_numbers("Brazil's population is 1 billion.", ev) == {1.0}


def test_template_answer_covers_every_outcome() -> None:
    text = template_answer(RESULTS, ["GDP"])
    assert (
        "Brazil: Population: 212,583,750; Capital: Brasília; no data available for government"
        in text
    )
    assert (
        '"Congo" matches several countries: Democratic Republic of the Congo, Republic of the Congo'
        in text
    )
    assert 'I couldn\'t find a country called "Wakanda".' in text
    assert "doesn't include: GDP" in text
