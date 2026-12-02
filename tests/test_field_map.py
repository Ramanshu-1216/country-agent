from app.tools.field_map import FIELDS, SUPPORTED_FIELDS, extract
from app.tools.rest_countries import CountryDirectory
from tests.conftest import CANADA, make_country

DIRECTORY = CountryDirectory(names_by_alpha3={"USA": "United States"})


def test_every_supported_field_extracts_from_a_full_record() -> None:
    facts, missing = extract(CANADA, list(SUPPORTED_FIELDS), DIRECTORY)
    assert missing == []
    assert set(facts) == set(FIELDS)


def test_display_values() -> None:
    facts, _ = extract(
        CANADA,
        [
            "population",
            "currency",
            "capital",
            "area",
            "borders",
            "calling_code",
            "languages",
            "memberships",
            "landlocked",
            "demonym",
        ],
        DIRECTORY,
    )
    assert facts["population"].display == "41,798,407"
    assert facts["population"].value == 41798407
    assert facts["currency"].display == "Canadian dollar (CAD, $)"
    assert facts["capital"].display == "Ottawa"
    assert facts["area"].display == "9,984,670 km² (3,855,101 mi²)"
    assert facts["borders"].display == "United States"
    assert facts["calling_code"].display == "+1"
    assert facts["languages"].display == "English, French"
    assert "NATO" in facts["memberships"].value["member_of"]
    assert "EU" in facts["memberships"].value["not_member_of"]
    assert facts["landlocked"].display == "No"
    assert facts["demonym"].display == "Canadian"


def test_missing_data_is_reported_not_invented() -> None:
    sparse = make_country("Atlantis", population=None, capitals=[], currencies=[])
    facts, missing = extract(sparse, ["population", "capital", "currency", "region"], DIRECTORY)
    assert missing == ["population", "capital", "currency"]
    assert set(facts) == {"region"}


def test_no_land_borders_is_a_fact_not_missing() -> None:
    island = make_country("Iceland", borders=[])
    facts, missing = extract(island, ["borders"], DIRECTORY)
    assert facts["borders"].display == "None (no land borders)" and missing == []


def test_multi_capital_shows_roles() -> None:
    za = make_country(
        "South Africa",
        capitals=[
            {"name": "Pretoria", "attributes": {"executive": True}},
            {"name": "Cape Town", "attributes": {"legislative": True}},
            {"name": "Bloemfontein", "attributes": {"judicial": True}},
        ],
    )
    facts, _ = extract(za, ["capital"], DIRECTORY)
    assert (
        facts["capital"].display
        == "Pretoria (executive), Cape Town (legislative), Bloemfontein (judicial)"
    )


def test_unknown_border_code_falls_back_to_code() -> None:
    facts, _ = extract(make_country("X", borders=["ZZZ"]), ["borders"], CountryDirectory())
    assert facts["borders"].display == "ZZZ"
