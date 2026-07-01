"""Reconcile every source to ISO3 and write data/processed/master.csv."""

from __future__ import annotations

from monarchy_democracy.merge import build_master, save_master


def main() -> None:
    print("Building master dataset...")
    master = build_master()
    out = save_master(master)
    print(f"\nWrote {out} with {len(master)} countries and {master.shape[1]} columns.")
    coverage = {
        col: int(master[col].notna().sum())
        for col in [
            "democracy_index",
            "fh_total",
            "hdi",
            "happiness_score",
            "gdp_per_capita_ppp",
            "life_expectancy",
        ]
        if col in master.columns
    }
    print("Non-missing coverage by metric:")
    for col, n in coverage.items():
        print(f"  {col}: {n}")


if __name__ == "__main__":
    main()
