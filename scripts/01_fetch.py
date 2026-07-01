"""Fetch the World Bank economic and health indicators into data/raw/.

The index tables (Democracy Index, Freedom House, HDI, Happiness, government
system) are gathered separately by the retrieval subagents and also live in
data/raw/. This script handles the part that is best done programmatically.
"""

from __future__ import annotations

from pathlib import Path

from monarchy_democracy.resolve import common_name
from monarchy_democracy.sources.worldbank import fetch_worldbank


def main() -> None:
    raw = Path("data/raw")
    raw.mkdir(parents=True, exist_ok=True)
    print("Fetching World Bank indicators...")
    wb = fetch_worldbank()
    wb["country"] = wb["iso3"].map(common_name)
    out = raw / "worldbank.csv"
    wb.to_csv(out, index=False)
    print(f"Wrote {out} with {len(wb)} countries.")


if __name__ == "__main__":
    main()
