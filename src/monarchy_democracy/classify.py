"""Fine-grained regime typology.

Every country is mapped to a leaf in a small tree of governing systems. The tree
follows the standard "systems of government" classification used by the CIA World
Factbook and Wikipedia, with monarchies split by how much real power the monarch
holds, and republics split by how executive power is organised.

Tree:

    Governing system
    |- Monarchy
    |   |- Absolute monarchy            (ABS)
    |   |- Constitutional monarchy
    |       |- Ceremonial / parliamentary (CMC)
    |       |- Semi-constitutional        (SCM)
    |- Republic
    |   |- Presidential republic        (PRES)
    |   |- Semi-presidential republic   (SEMI)
    |   |- Parliamentary republic       (PARL)
    |   |- One-party state              (ONE)
    |- Other / hybrid
        |- Theocracy                    (THEO)
        |- Provisional / military       (PROV)
"""

from __future__ import annotations

import pandas as pd

# Leaf codes
ABS = "ABS"
CMC = "CMC"
SCM = "SCM"
PRES = "PRES"
SEMI = "SEMI"
PARL = "PARL"
ONE = "ONE"
THEO = "THEO"
PROV = "PROV"

LEAF_LABEL: dict[str, str] = {
    ABS: "Absolute monarchy",
    CMC: "Constitutional monarchy",
    SCM: "Semi-constitutional monarchy",
    PRES: "Presidential republic",
    SEMI: "Semi-presidential republic",
    PARL: "Parliamentary republic",
    ONE: "One-party state",
    THEO: "Theocracy",
    PROV: "Provisional government",
}

# Short label used on crowded figures
LEAF_SHORT: dict[str, str] = {
    ABS: "Absolute mon.",
    CMC: "Const. mon.",
    SCM: "Semi-const. mon.",
    PRES: "Presidential",
    SEMI: "Semi-presidential",
    PARL: "Parliamentary",
    ONE: "One-party",
    THEO: "Theocracy",
    PROV: "Provisional",
}

LEAF_FAMILY: dict[str, str] = {
    ABS: "Monarchy",
    CMC: "Monarchy",
    SCM: "Monarchy",
    PRES: "Republic",
    SEMI: "Republic",
    PARL: "Republic",
    ONE: "Republic",
    THEO: "Other",
    PROV: "Other",
}

# Branch is a middle level of the tree (used for the monarchy split mainly)
LEAF_BRANCH: dict[str, str] = {
    ABS: "Absolute monarchy",
    CMC: "Constitutional monarchy",
    SCM: "Constitutional monarchy",
    PRES: "Republic",
    SEMI: "Republic",
    PARL: "Republic",
    ONE: "Republic",
    THEO: "Other",
    PROV: "Other",
}

# Curated authoritative mapping ISO3 -> leaf code.
# Monarchy categories reflect how much governing power the monarch actually holds.
REGIME: dict[str, str] = {
    # ---- Europe ----
    "ALB": PARL, "AND": CMC, "AUT": PARL, "BLR": PRES, "BEL": CMC, "BIH": PARL,
    "BGR": PARL, "HRV": PARL, "CYP": PRES, "CZE": PARL, "DNK": CMC, "EST": PARL,
    "FIN": PARL, "FRA": SEMI, "DEU": PARL, "GRC": PARL, "HUN": PARL, "ISL": PARL,
    "IRL": PARL, "ITA": PARL, "LVA": PARL, "LIE": SCM, "LTU": SEMI, "LUX": CMC,
    "MLT": PARL, "MDA": PARL, "MCO": SCM, "MNE": PARL, "NLD": CMC, "MKD": PARL,
    "NOR": CMC, "POL": SEMI, "PRT": SEMI, "ROU": SEMI, "RUS": SEMI, "SMR": PARL,
    "SRB": PARL, "SVK": PARL, "SVN": PARL, "ESP": CMC, "SWE": CMC, "CHE": PARL,
    "UKR": SEMI, "GBR": CMC, "VAT": ABS, "XKX": PARL,
    # ---- Asia ----
    "AFG": PROV, "ARM": PARL, "AZE": PRES, "BHR": SCM, "BGD": PARL, "BTN": CMC,
    "BRN": ABS, "KHM": CMC, "CHN": ONE, "GEO": PARL, "IND": PARL, "IDN": PRES,
    "IRN": THEO, "IRQ": PARL, "ISR": PARL, "JPN": CMC, "JOR": SCM, "KAZ": PRES,
    "KWT": SCM, "KGZ": PRES, "LAO": ONE, "LBN": PARL, "MYS": CMC, "MDV": PRES,
    "MNG": SEMI, "MMR": PROV, "NPL": PARL, "PRK": ONE, "OMN": ABS, "PAK": PARL,
    "PHL": PRES, "QAT": ABS, "SAU": ABS, "SGP": PARL, "KOR": PRES, "LKA": SEMI,
    "SYR": PROV, "TWN": SEMI, "TJK": PRES, "THA": CMC, "TKM": PRES, "ARE": ABS,
    "UZB": PRES, "VNM": ONE, "YEM": PROV, "TUR": PRES,
    # ---- Africa ----
    "DZA": SEMI, "AGO": PRES, "BEN": PRES, "BWA": PARL, "BFA": PROV, "BDI": PRES,
    "CPV": SEMI, "CMR": PRES, "CAF": SEMI, "TCD": PROV, "COM": PRES, "COG": PRES,
    "COD": SEMI, "CIV": PRES, "DJI": PRES, "EGY": PRES, "GNQ": PRES, "ERI": ONE,
    "SWZ": ABS, "ETH": PARL, "GAB": PROV, "GMB": PRES, "GHA": PRES, "GIN": PROV,
    "GNB": SEMI, "KEN": PRES, "LSO": CMC, "LBR": PRES, "LBY": PROV, "MDG": SEMI,
    "MWI": PRES, "MLI": PROV, "MRT": PRES, "MUS": PARL, "MAR": SCM, "MOZ": PRES,
    "NAM": PRES, "NER": PROV, "NGA": PRES, "RWA": PRES, "STP": SEMI, "SEN": PRES,
    "SYC": PRES, "SLE": PRES, "SOM": PARL, "ZAF": PARL, "SSD": PRES, "SDN": PROV,
    "TZA": PRES, "TGO": PRES, "TUN": PRES, "UGA": PRES, "ZMB": PRES, "ZWE": PRES,
    # ---- Americas ----
    "ATG": CMC, "ARG": PRES, "BHS": CMC, "BRB": PARL, "BLZ": CMC, "BOL": PRES,
    "BRA": PRES, "CAN": CMC, "CHL": PRES, "COL": PRES, "CRI": PRES, "CUB": ONE,
    "DMA": PARL, "DOM": PRES, "ECU": PRES, "SLV": PRES, "GRD": CMC, "GTM": PRES,
    "GUY": PRES, "HTI": SEMI, "HND": PRES, "JAM": CMC, "MEX": PRES, "NIC": PRES,
    "PAN": PRES, "PRY": PRES, "PER": PRES, "KNA": CMC, "LCA": CMC, "VCT": CMC,
    "SUR": PARL, "TTO": PARL, "USA": PRES, "URY": PRES, "VEN": PRES,
    # ---- Oceania ----
    "AUS": CMC, "FJI": PARL, "KIR": PRES, "MHL": PARL, "FSM": PRES, "NRU": PARL,
    "NZL": CMC, "PLW": PRES, "PNG": CMC, "WSM": PARL, "SLB": CMC, "TON": SCM,
    "TUV": CMC, "VUT": PARL,
}


def regime_leaf(iso3: str) -> str | None:
    """Return the leaf code for an ISO3 country code, or None if unknown."""
    return REGIME.get(iso3.upper())


def classify_from_government_text(constitutional_form: str, head_of_state_basis: str) -> str | None:
    """Best-effort leaf code from free-text government descriptions.

    Used only to fill gaps for countries not in the curated table.
    """
    form = (constitutional_form or "").lower()
    basis = (head_of_state_basis or "").lower()
    text = f"{form} {basis}"

    if "provisional" in text or "transitional" in text or "military" in text or "junta" in text:
        return PROV
    if "theocra" in text:
        return THEO
    if "absolute" in form:
        return ABS
    if "monarch" in form:
        if "executive" in basis or "semi" in basis:
            return SCM
        return CMC
    if "one-party" in text or "one party" in text or "communist" in text:
        return ONE
    if "semi-presidential" in text or "semi presidential" in text:
        return SEMI
    if "parliament" in text or "dependent on the legislature" in text:
        return PARL
    if "presidential" in text or "executive presidency" in text:
        return PRES
    return None


def build_classification_frame(extra: dict[str, str] | None = None) -> pd.DataFrame:
    """Return a DataFrame with one row per classified country.

    Columns: iso3, leaf, regime_label, regime_short, family, branch, is_monarchy,
    monarchy_type.
    """
    table = dict(REGIME)
    if extra:
        for iso3, leaf in extra.items():
            table.setdefault(iso3.upper(), leaf)

    rows = []
    for iso3, leaf in sorted(table.items()):
        family = LEAF_FAMILY[leaf]
        rows.append(
            {
                "iso3": iso3,
                "leaf": leaf,
                "regime_label": LEAF_LABEL[leaf],
                "regime_short": LEAF_SHORT[leaf],
                "family": family,
                "branch": LEAF_BRANCH[leaf],
                "is_monarchy": family == "Monarchy",
                "monarchy_type": (
                    "Absolute"
                    if leaf == ABS
                    else "Constitutional"
                    if leaf in (CMC, SCM)
                    else "NA"
                ),
            }
        )
    return pd.DataFrame(rows)
