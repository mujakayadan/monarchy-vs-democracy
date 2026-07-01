"""Tiny World Bank API client.

The World Bank open data API is public and needs no key. We pull the most recent
non-empty value per country for a set of indicators and return them keyed by ISO3.
"""

from __future__ import annotations

import time

import pandas as pd
import requests

API = "https://api.worldbank.org/v2/country/all/indicator/{indicator}"

# Indicator codes -> friendly column names
INDICATORS: dict[str, str] = {
    "NY.GDP.PCAP.PP.CD": "gdp_per_capita_ppp",
    "SP.DYN.LE00.IN": "life_expectancy",
    "SP.POP.TOTL": "population",
}


def _valid_iso3(code: str) -> bool:
    """World Bank mixes in regional aggregates. Keep only real 3-letter codes.

    Aggregates use codes that are not standard ISO3 (for example, ``WLD``, ``EUU``,
    ``ARB``). We filter those out later when merging against the country list, but a
    cheap first pass is to require three alphabetic upper-case characters.
    """
    return len(code) == 3 and code.isalpha() and code.isupper()


def fetch_indicator(indicator: str, *, timeout: int = 60, retries: int = 3) -> dict[str, float]:
    """Return ``{iso3: value}`` for the most recent non-empty year per country."""
    params = {"format": "json", "per_page": "20000", "mrnev": "1"}
    url = API.format(indicator=indicator)
    last_err: Exception | None = None
    for attempt in range(retries):
        try:
            resp = requests.get(url, params=params, timeout=timeout)
            resp.raise_for_status()
            payload = resp.json()
            break
        except Exception as err:  # noqa: BLE001 - retry on any network/JSON error
            last_err = err
            time.sleep(2 * (attempt + 1))
    else:
        raise RuntimeError(f"World Bank request failed for {indicator}: {last_err}")

    if not isinstance(payload, list) or len(payload) < 2 or payload[1] is None:
        return {}

    out: dict[str, float] = {}
    for row in payload[1]:
        iso3 = row.get("countryiso3code") or ""
        value = row.get("value")
        if value is None or not _valid_iso3(iso3):
            continue
        out[iso3] = float(value)
    return out


def fetch_worldbank() -> pd.DataFrame:
    """Fetch all configured indicators and return a tidy DataFrame keyed by ISO3."""
    frames: list[pd.DataFrame] = []
    for code, name in INDICATORS.items():
        values = fetch_indicator(code)
        frame = pd.DataFrame(
            {"iso3": list(values.keys()), name: list(values.values())}
        )
        frames.append(frame.set_index("iso3"))

    if not frames:
        return pd.DataFrame(columns=["iso3", *INDICATORS.values()])

    merged = pd.concat(frames, axis=1).reset_index()
    return merged
