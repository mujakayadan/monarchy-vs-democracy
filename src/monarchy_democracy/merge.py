"""Reconcile every source to ISO3 and build the merged master dataset."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from . import classify
from .resolve import common_name, to_iso3

RAW = Path("data/raw")
PROCESSED = Path("data/processed")


def _read_csv(name: str) -> pd.DataFrame | None:
    path = RAW / name
    if not path.exists():
        print(f"  [warn] missing raw file: {path}")
        return None
    df = pd.read_csv(path)
    print(f"  loaded {name}: {len(df)} rows")
    return df


def _attach_iso3(df: pd.DataFrame, name_col: str = "country") -> pd.DataFrame:
    """Add an iso3 column from a country-name column, dropping unresolved rows."""
    df = df.copy()
    df["iso3"] = df[name_col].astype(str).map(to_iso3)
    unresolved = df[df["iso3"].isna()][name_col].tolist()
    if unresolved:
        print(f"  [warn] unresolved names: {sorted(set(unresolved))}")
    df = df.dropna(subset=["iso3"])
    df = df.drop_duplicates(subset=["iso3"], keep="first")
    return df


def _coerce_numeric(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    for col in cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    return df


def build_master() -> pd.DataFrame:
    """Build and return the merged master dataset keyed by ISO3."""
    # 1. Classification (curated), optionally filled from the gov-system table.
    gov = _read_csv("gov_system.csv")
    extra: dict[str, str] = {}
    if gov is not None:
        gov = _attach_iso3(gov)
        for _, row in gov.iterrows():
            iso3 = row["iso3"]
            if classify.regime_leaf(iso3) is None:
                leaf = classify.classify_from_government_text(
                    str(row.get("constitutional_form", "")),
                    str(row.get("head_of_state_basis", "")),
                )
                if leaf:
                    extra[iso3] = leaf
    classification = classify.build_classification_frame(extra=extra)

    master = classification.copy()
    master["country"] = master["iso3"].map(common_name)

    # 2. Democracy Index.
    dem = _read_csv("democracy_index.csv")
    if dem is not None:
        dem = _attach_iso3(dem)
        dem = _coerce_numeric(
            dem,
            [
                "democracy_index",
                "electoral_process",
                "functioning_of_government",
                "political_participation",
                "political_culture",
                "civil_liberties",
            ],
        )
        keep = [c for c in dem.columns if c not in ("country",)]
        master = master.merge(dem[keep], on="iso3", how="left")

    # 3. Freedom House.
    fh = _read_csv("freedom_house.csv")
    if fh is not None:
        fh = _attach_iso3(fh)
        fh = _coerce_numeric(fh, ["fh_total", "fh_political_rights", "fh_civil_liberties"])
        keep = [c for c in fh.columns if c not in ("country",)]
        master = master.merge(fh[keep], on="iso3", how="left")

    # 4. HDI.
    hdi = _read_csv("hdi.csv")
    if hdi is not None:
        hdi = _attach_iso3(hdi)
        hdi = _coerce_numeric(hdi, ["hdi"])
        master = master.merge(hdi[["iso3", "hdi"]], on="iso3", how="left")

    # 5. Happiness.
    happy = _read_csv("happiness.csv")
    if happy is not None:
        happy = _attach_iso3(happy)
        happy = _coerce_numeric(happy, ["happiness_score"])
        master = master.merge(happy[["iso3", "happiness_score"]], on="iso3", how="left")

    # 6. World Bank (economic / health), cached by the fetch step.
    wb = _read_csv("worldbank.csv")
    if wb is not None:
        wb = _coerce_numeric(
            wb, ["gdp_per_capita_ppp", "life_expectancy", "population"]
        )
        keep = [c for c in wb.columns if c != "country"]
        master = master.merge(wb[keep], on="iso3", how="left")

    # Derived columns.
    if "gdp_per_capita_ppp" in master.columns:
        master["log_gdp_per_capita"] = np.log10(master["gdp_per_capita_ppp"])

    master = master.sort_values("country").reset_index(drop=True)
    return master


def save_master(master: pd.DataFrame) -> Path:
    PROCESSED.mkdir(parents=True, exist_ok=True)
    out = PROCESSED / "master.csv"
    master.to_csv(out, index=False)
    return out
