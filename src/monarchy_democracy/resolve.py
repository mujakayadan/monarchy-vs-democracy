"""Resolve free-text country names to ISO 3166-1 alpha-3 codes.

The published index tables use a mix of common names and spellings. We resolve
them with pycountry and a manual fixup table for the awkward cases.
"""

from __future__ import annotations

import re

import pycountry

# Common names / spellings that pycountry does not resolve directly.
MANUAL: dict[str, str] = {
    "bolivia": "BOL",
    "brunei": "BRN",
    "cape verde": "CPV",
    "cabo verde": "CPV",
    "congo (brazzaville)": "COG",
    "republic of the congo": "COG",
    "congo, republic of the": "COG",
    "congo": "COG",
    "congo (kinshasa)": "COD",
    "democratic republic of the congo": "COD",
    "dr congo": "COD",
    "drc": "COD",
    "congo, democratic republic of the": "COD",
    "czech republic": "CZE",
    "czechia": "CZE",
    "ivory coast": "CIV",
    "cote d'ivoire": "CIV",
    "côte d'ivoire": "CIV",
    "cote d`ivoire": "CIV",
    "east timor": "TLS",
    "timor-leste": "TLS",
    "timor leste": "TLS",
    "eswatini": "SWZ",
    "swaziland": "SWZ",
    "the gambia": "GMB",
    "gambia": "GMB",
    "iran": "IRN",
    "laos": "LAO",
    "lao pdr": "LAO",
    "micronesia": "FSM",
    "federated states of micronesia": "FSM",
    "moldova": "MDA",
    "north korea": "PRK",
    "korea, north": "PRK",
    "south korea": "KOR",
    "korea, south": "KOR",
    "republic of korea": "KOR",
    "russia": "RUS",
    "syria": "SYR",
    "tanzania": "TZA",
    "turkey": "TUR",
    "türkiye": "TUR",
    "turkiye": "TUR",
    "united states": "USA",
    "united states of america": "USA",
    "us": "USA",
    "usa": "USA",
    "united kingdom": "GBR",
    "uk": "GBR",
    "great britain": "GBR",
    "venezuela": "VEN",
    "vietnam": "VNM",
    "viet nam": "VNM",
    "north macedonia": "MKD",
    "macedonia": "MKD",
    "palestine": "PSE",
    "state of palestine": "PSE",
    "kosovo": "XKX",
    "taiwan": "TWN",
    "hong kong": "HKG",
    "the bahamas": "BHS",
    "bahamas": "BHS",
    "cape verde islands": "CPV",
    "burma": "MMR",
    "myanmar": "MMR",
    "saint kitts and nevis": "KNA",
    "st kitts and nevis": "KNA",
    "saint lucia": "LCA",
    "st lucia": "LCA",
    "saint vincent and the grenadines": "VCT",
    "st vincent and the grenadines": "VCT",
    "antigua and barbuda": "ATG",
    "trinidad and tobago": "TTO",
    "sao tome and principe": "STP",
    "são tomé and príncipe": "STP",
    "united arab emirates": "ARE",
    "uae": "ARE",
    "sudan": "SDN",
    "south sudan": "SSD",
    "guinea-bissau": "GNB",
    "guinea bissau": "GNB",
    "papua new guinea": "PNG",
    "solomon islands": "SLB",
    "dominican republic": "DOM",
    "central african republic": "CAF",
    "equatorial guinea": "GNQ",
    "marshall islands": "MHL",
    "vatican city": "VAT",
    "holy see": "VAT",
    "slovak republic": "SVK",
}


def _clean(name: str) -> str:
    name = name.strip().lower()
    name = re.sub(r"\s+", " ", name)
    # Drop footnote markers and trailing parenthetical asides that hurt matching.
    name = re.sub(r"\[[^\]]*\]", "", name)
    name = name.strip(" *.")
    return name


def to_iso3(name: str) -> str | None:
    """Resolve a single country name to ISO3, or None if it cannot be matched."""
    if not name:
        return None
    key = _clean(name)
    if key in MANUAL:
        return MANUAL[key]

    # Exact pycountry lookups.
    try:
        rec = pycountry.countries.lookup(key)
        return rec.alpha_3
    except LookupError:
        pass

    # Strip common decorations and retry.
    stripped = re.sub(r"\(.*?\)", "", key).strip()
    if stripped and stripped != key:
        if stripped in MANUAL:
            return MANUAL[stripped]
        try:
            return pycountry.countries.lookup(stripped).alpha_3
        except LookupError:
            pass

    # Fuzzy search as a last resort.
    try:
        matches = pycountry.countries.search_fuzzy(key)
        if matches:
            return matches[0].alpha_3
    except LookupError:
        pass
    return None


def common_name(iso3: str) -> str:
    """Return a readable common name for an ISO3 code."""
    try:
        rec = pycountry.countries.lookup(iso3)
    except LookupError:
        return iso3
    return getattr(rec, "common_name", None) or rec.name
