"""Deterministic mapping from REST Countries v5 records to answerable facts.

This is the grounding boundary of the system: the LLM never reads raw API payloads. Each
supported field has one extractor that returns a `Fact` (machine value + display string) or
`None` when the record has no data for it. Adding a field = one entry in `FIELDS`.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Literal, get_args

from app.tools.rest_countries import Country, CountryDirectory

FieldName = Literal[
    "official_name",
    "capital",
    "population",
    "currency",
    "languages",
    "region",
    "subregion",
    "continents",
    "area",
    "borders",
    "timezones",
    "calling_code",
    "internet_tld",
    "driving_side",
    "flag",
    "demonym",
    "landlocked",
    "un_member",
    "memberships",
    "government_type",
    "start_of_week",
    "measurement_system",
    "coordinates",
    "iso_codes",
]

SUPPORTED_FIELDS: tuple[str, ...] = get_args(FieldName)

# Used when a question names a country but no specific attribute ("Tell me about Peru").
OVERVIEW_FIELDS: tuple[FieldName, ...] = (
    "official_name",
    "capital",
    "population",
    "region",
    "currency",
    "languages",
)

FIELD_DESCRIPTIONS: dict[str, str] = {
    "official_name": "official/full name of the country",
    "capital": "capital city or cities",
    "population": "number of inhabitants",
    "currency": "currency or currencies used (name, ISO code, symbol)",
    "languages": "languages spoken / official languages",
    "region": "world region (e.g. Europe, Asia)",
    "subregion": "sub-region (e.g. Western Europe)",
    "continents": "continent(s)",
    "area": "land area in km² and mi²",
    "borders": "neighbouring countries sharing a land border",
    "timezones": "UTC offsets / time zones",
    "calling_code": "international dialling code",
    "internet_tld": "internet country domain (e.g. .jp)",
    "driving_side": "which side of the road cars drive on",
    "flag": "flag emoji and description",
    "demonym": "what people from the country are called",
    "landlocked": "whether it has no coastline",
    "un_member": "whether it is a UN member state",
    "memberships": "membership in EU, NATO, G7, G20, BRICS, OPEC, Commonwealth, etc.",
    "government_type": "type of government",
    "start_of_week": "first day of the week",
    "measurement_system": "metric or imperial, Celsius or Fahrenheit",
    "coordinates": "latitude/longitude of the geographic centre",
    "iso_codes": "ISO 3166 alpha-2 / alpha-3 / numeric codes",
}

_MEMBERSHIP_LABELS = {
    "un": "UN",
    "eu": "EU",
    "eurozone": "Eurozone",
    "schengen": "Schengen Area",
    "nato": "NATO",
    "commonwealth": "Commonwealth",
    "oecd": "OECD",
    "g7": "G7",
    "g20": "G20",
    "brics": "BRICS",
    "opec": "OPEC",
    "african_union": "African Union",
    "asean": "ASEAN",
    "arab_league": "Arab League",
}


@dataclass(frozen=True)
class Fact:
    value: Any
    display: str


Extractor = Callable[[Country, CountryDirectory], Fact | None]


def _yes_no(flag: Any) -> Fact | None:
    return None if flag is None else Fact(bool(flag), "Yes" if flag else "No")


def _join(items: list[str]) -> str:
    return ", ".join(i for i in items if i)


# -- extractors -------------------------------------------------------------------------------
def _official_name(c: Country, _: CountryDirectory) -> Fact | None:
    name = (c.get("names") or {}).get("official")
    return Fact(name, name) if name else None


def _capital(c: Country, _: CountryDirectory) -> Fact | None:
    capitals = c.get("capitals") or []
    if not capitals:
        return None
    parts = []
    for cap in capitals:
        roles = [r for r, on in (cap.get("attributes") or {}).items() if on and r != "primary"]
        parts.append(
            f"{cap.get('name')} ({', '.join(roles)})"
            if roles and len(capitals) > 1
            else str(cap.get("name"))
        )
    return Fact([cap.get("name") for cap in capitals], _join(parts))


def _population(c: Country, _: CountryDirectory) -> Fact | None:
    pop = c.get("population")
    return None if pop is None else Fact(int(pop), f"{int(pop):,}")


def _currency(c: Country, _: CountryDirectory) -> Fact | None:
    currencies = c.get("currencies") or []
    if not currencies:
        return None
    display = _join(
        [
            f"{cur.get('name')} ({cur.get('code')}{', ' + cur['symbol'] if cur.get('symbol') else ''})"
            for cur in currencies
        ]
    )
    return Fact([cur.get("code") for cur in currencies], display)


def _languages(c: Country, _: CountryDirectory) -> Fact | None:
    langs = [lang.get("name") for lang in c.get("languages") or [] if lang.get("name")]
    return Fact(langs, _join(langs)) if langs else None


def _simple(key: str) -> Extractor:
    def extract(c: Country, _: CountryDirectory) -> Fact | None:
        val = c.get(key)
        return Fact(val, str(val)) if val else None

    return extract


def _list(key: str) -> Extractor:
    def extract(c: Country, _: CountryDirectory) -> Fact | None:
        vals = c.get(key) or []
        return Fact(vals, _join(vals)) if vals else None

    return extract


def _area(c: Country, _: CountryDirectory) -> Fact | None:
    area = c.get("area") or {}
    km, mi = area.get("kilometers"), area.get("miles")
    if km is None:
        return None
    display = f"{km:,.0f} km²" + (f" ({mi:,.0f} mi²)" if mi is not None else "")
    return Fact({"km2": km, "mi2": mi}, display)


def _borders(c: Country, directory: CountryDirectory) -> Fact | None:
    if "borders" not in c:
        return None
    codes = c.get("borders") or []
    if not codes:
        return Fact([], "None (no land borders)")
    names = [directory.name_for(code) for code in codes]
    return Fact(names, _join(names))


def _calling_code(c: Country, _: CountryDirectory) -> Fact | None:
    codes = c.get("calling_codes") or []
    return Fact(codes, _join([f"+{code}" for code in codes])) if codes else None


def _driving_side(c: Country, _: CountryDirectory) -> Fact | None:
    side = (c.get("cars") or {}).get("driving_side")
    return Fact(side, side) if side else None


def _flag(c: Country, _: CountryDirectory) -> Fact | None:
    flag = c.get("flag") or {}
    if not flag:
        return None
    display = " ".join(p for p in (flag.get("emoji"), flag.get("description")) if p)
    return Fact({"emoji": flag.get("emoji"), "png": flag.get("url_png")}, display or "n/a")


def _demonym(c: Country, _: CountryDirectory) -> Fact | None:
    eng = (c.get("demonyms") or {}).get("eng") or {}
    forms = sorted({v for v in (eng.get("m"), eng.get("f")) if v})
    return Fact(forms, " / ".join(forms)) if forms else None


def _landlocked(c: Country, _: CountryDirectory) -> Fact | None:
    return _yes_no(c.get("landlocked"))


def _un_member(c: Country, _: CountryDirectory) -> Fact | None:
    return _yes_no((c.get("classification") or {}).get("un_member"))


def _memberships(c: Country, _: CountryDirectory) -> Fact | None:
    members = c.get("memberships")
    if not members:
        return None
    yes = [label for key, label in _MEMBERSHIP_LABELS.items() if members.get(key)]
    no = [
        label
        for key, label in _MEMBERSHIP_LABELS.items()
        if key in members and not members.get(key)
    ]
    return Fact(
        {"member_of": yes, "not_member_of": no},
        f"Member of: {_join(yes) or 'none listed'}; not a member of: {_join(no) or 'n/a'}",
    )


def _start_of_week(c: Country, _: CountryDirectory) -> Fact | None:
    day = (c.get("date") or {}).get("start_of_week")
    return Fact(day, day.capitalize()) if day else None


def _measurement(c: Country, _: CountryDirectory) -> Fact | None:
    units = c.get("units") or {}
    if not units:
        return None
    return Fact(
        units,
        f"{units.get('measurement_system', 'n/a')} system, {units.get('temperature_scale', 'n/a')}",
    )


def _coordinates(c: Country, _: CountryDirectory) -> Fact | None:
    coords = c.get("coordinates") or {}
    lat, lng = coords.get("lat"), coords.get("lng")
    return None if lat is None or lng is None else Fact(coords, f"{lat}, {lng}")


def _iso_codes(c: Country, _: CountryDirectory) -> Fact | None:
    codes = c.get("codes") or {}
    picked = {k: codes.get(k) for k in ("alpha_2", "alpha_3", "ccn3") if codes.get(k)}
    return Fact(picked, ", ".join(f"{k}: {v}" for k, v in picked.items())) if picked else None


FIELDS: dict[str, Extractor] = {
    "official_name": _official_name,
    "capital": _capital,
    "population": _population,
    "currency": _currency,
    "languages": _languages,
    "region": _simple("region"),
    "subregion": _simple("subregion"),
    "continents": _list("continents"),
    "area": _area,
    "borders": _borders,
    "timezones": _list("timezones"),
    "calling_code": _calling_code,
    "internet_tld": _list("tlds"),
    "driving_side": _driving_side,
    "flag": _flag,
    "demonym": _demonym,
    "landlocked": _landlocked,
    "un_member": _un_member,
    "memberships": _memberships,
    "government_type": _simple("government_type"),
    "start_of_week": _start_of_week,
    "measurement_system": _measurement,
    "coordinates": _coordinates,
    "iso_codes": _iso_codes,
}

assert set(FIELDS) == set(SUPPORTED_FIELDS), "every FieldName needs exactly one extractor"


def extract(
    country: Country, fields: list[str], directory: CountryDirectory
) -> tuple[dict[str, Fact], list[str]]:
    """Return (facts found, fields requested but absent from this record)."""
    facts: dict[str, Fact] = {}
    missing: list[str] = []
    for name in fields:
        extractor = FIELDS.get(name)
        fact = extractor(country, directory) if extractor else None
        if fact is None:
            missing.append(name)
        else:
            facts[name] = fact
    return facts, missing
