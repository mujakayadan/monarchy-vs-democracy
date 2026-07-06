"""Turn analysis results into LaTeX table fragments and inline macros.

Everything the paper states numerically is generated here from the result files,
so the text always matches the data.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from . import classify

RESULTS = Path("results")
TABLES = Path("paper/tables")
TABLES_TR = Path("paper/tables_tr")

FAMILY_TR = {"Monarchy": "Monarşi", "Republic": "Cumhuriyet", "Other": "Diğer"}

LEAF_LABEL_TR: dict[str, str] = {
    "ABS": "Mutlak monarşi",
    "CMC": "Anayasal monarşi",
    "SCM": "Yarı anayasal monarşi",
    "PRES": "Başkanlık cumhuriyeti",
    "SEMI": "Yarı başkanlık cumhuriyeti",
    "PARL": "Parlamenter cumhuriyet",
    "ONE": "Tek partili rejim",
    "THEO": "Teokrasi",
    "PROV": "Geçici hükümet",
}


def _fmt_p(p: float) -> str:
    if pd.isna(p):
        return "--"
    if p < 0.001:
        return "$<0.001$"
    return f"{p:.3f}"


def _esc(text: str) -> str:
    return str(text).replace("&", r"\&").replace("%", r"\%").replace("_", r"\_")


def descriptives_table() -> str:
    df = pd.read_csv(RESULTS / "descriptives_family.csv")
    order = {"Monarchy": 0, "Republic": 1, "Other": 2}
    df = df.sort_values("group", key=lambda s: s.map(order))
    lines = [
        r"\begin{tabular}{lrrrrrr}",
        r"\toprule",
        r"Family & $n$ & Democracy & Freedom & HDI & Happiness & Life exp. \\",
        r"\midrule",
    ]
    for _, r in df.iterrows():
        lines.append(
            f"{_esc(r['group'])} & {int(r['n'])} & "
            f"{r['democracy_index_mean']:.2f} & {r['fh_total_mean']:.1f} & "
            f"{r['hdi_mean']:.3f} & {r['happiness_score_mean']:.2f} & "
            f"{r['life_expectancy_mean']:.1f} \\\\"
        )
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines)


def leaf_descriptives_table() -> str:
    df = pd.read_csv(RESULTS / "descriptives_leaf.csv")
    df["label"] = df["group"].map(classify.LEAF_LABEL)
    df = df.sort_values("democracy_index_mean", ascending=False)
    lines = [
        r"\begin{tabular}{lrrrr}",
        r"\toprule",
        r"Regime type & $n$ & Democracy & Freedom & HDI \\",
        r"\midrule",
    ]
    for _, r in df.iterrows():
        lines.append(
            f"{_esc(r['label'])} & {int(r['n'])} & "
            f"{r['democracy_index_mean']:.2f} & {r['fh_total_mean']:.1f} & "
            f"{r['hdi_mean']:.3f} \\\\"
        )
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines)


def kruskal_table() -> str:
    df = pd.read_csv(RESULTS / "kruskal_family.csv")
    pretty = {
        "democracy_index": "Democracy Index",
        "fh_total": "Freedom House score",
        "hdi": "Human Development Index",
        "happiness_score": "Happiness ladder",
        "life_expectancy": "Life expectancy",
        "gdp_per_capita_ppp": "GDP per capita (PPP)",
    }
    lines = [
        r"\begin{tabular}{lrr}",
        r"\toprule",
        r"Metric & $H$ & $p$ \\",
        r"\midrule",
    ]
    for _, r in df.iterrows():
        lines.append(
            f"{_esc(pretty.get(r['metric'], r['metric']))} & "
            f"{r['H']:.2f} & {_fmt_p(r['p_value'])} \\\\"
        )
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines)


def ols_table() -> str:
    df = pd.read_csv(RESULTS / "ols_coefficients.csv")
    rename = {
        "Intercept": "Intercept (Republic)",
        "C(family)[T.Monarchy]": "Monarchy (vs Republic)",
        "C(family)[T.Other]": "Other (vs Republic)",
        "log_gdp_per_capita": "Log GDP per capita",
    }
    lines = [
        r"\begin{tabular}{lrrr}",
        r"\toprule",
        r"Term & Coef. & Std. err. & $p$ \\",
        r"\midrule",
    ]
    for _, r in df.iterrows():
        lines.append(
            f"{_esc(rename.get(r['term'], r['term']))} & "
            f"{r['coef']:.3f} & {r['std_err']:.3f} & {_fmt_p(r['p_value'])} \\\\"
        )
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines)


def rf_importance_table() -> str:
    fam = pd.read_csv(RESULTS / "rf_family_importance.csv")
    lines = [
        r"\begin{tabular}{lr}",
        r"\toprule",
        r"Feature & Importance \\",
        r"\midrule",
    ]
    for _, r in fam.iterrows():
        lines.append(f"{_esc(r['feature'])} & {r['importance']:.3f} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines)


def coverage_table() -> str:
    summary = json.loads((RESULTS / "summary.json").read_text(encoding="utf-8"))
    rows = [
        ("Democracy Index", summary.get("n_democracy_index", "--"), "2024"),
        ("Freedom House score", summary.get("n_freedom_house", "--"), "2024"),
        ("Human Development Index", summary.get("n_hdi", "--"), "2023"),
        ("Happiness ladder", summary.get("n_happiness", "--"), "2022--2024"),
        ("GDP per capita (PPP)", summary.get("n_gdp", "--"), "latest"),
        ("Life expectancy", summary.get("n_life_expectancy", "--"), "latest"),
    ]
    lines = [
        r"\begin{tabular}{lrr}",
        r"\toprule",
        r"Measure & Countries & Year(s) \\",
        r"\midrule",
    ]
    for measure, n, year in rows:
        lines.append(f"{_esc(measure)} & {n} & {_esc(year)} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines)


def macros() -> str:
    summary = json.loads((RESULTS / "summary.json").read_text(encoding="utf-8"))
    fam = summary["mean_democracy_by_family"]
    mon = summary["mean_democracy_by_monarchy_type"]

    def g(d: dict, key: str) -> str:
        v = d.get(key)
        return f"{v:.2f}" if isinstance(v, (int, float)) else "--"

    cmds = {
        "nCountries": summary["n_countries"],
        "nCompleteCase": summary.get("n_complete_case", "--"),
        "nOls": summary.get("n_ols", "--"),
        "nMonarchies": summary["n_monarchies"],
        "nRepublics": summary.get("n_republics", "--"),
        "nOther": summary.get("n_other", "--"),
        "nRegimeLeaves": summary.get("n_regime_leaves", 9),
        "nPresidential": summary.get("n_presidential", "--"),
        "nParliamentary": summary.get("n_parliamentary", "--"),
        "nCeremonialMonarchy": summary.get("n_ceremonial_monarchy", "--"),
        "nDemocracyIndex": summary["n_with_democracy_index"],
        "nFreedomHouse": summary.get("n_freedom_house", "--"),
        "nHdi": summary.get("n_hdi", "--"),
        "nHappiness": summary.get("n_happiness", "--"),
        "nGdp": summary.get("n_gdp", "--"),
        "nLifeExpectancy": summary.get("n_life_expectancy", "--"),
        "meanDemMonarchy": g(fam, "Monarchy"),
        "meanDemRepublic": g(fam, "Republic"),
        "meanDemOther": g(fam, "Other"),
        "meanDemAbsolute": g(mon, "Absolute"),
        "meanDemConstitutional": g(mon, "Constitutional"),
        "olsRtwoFamily": summary["ols_r2_family_only"],
        "olsRtwoFamilyGdp": summary["ols_r2_family_plus_gdp"],
        "kmeansAri": f"{summary['kmeans_ari_vs_family']:.3f}",
        "rfFamilyAcc": f"{summary['rf_family_cv_accuracy']:.3f}",
        "rfDemocracyRtwo": f"{summary['rf_democracy_cv_r2']:.3f}",
        "pcaVarOne": f"{summary['pca_explained_variance'][0] * 100:.0f}",
        "pcaVarTwo": f"{summary['pca_explained_variance'][1] * 100:.0f}",
    }
    return "\n".join(rf"\newcommand{{\{k}}}{{{v}}}" for k, v in cmds.items())


def write_all() -> None:
    TABLES.mkdir(parents=True, exist_ok=True)
    (TABLES / "descriptives_family.tex").write_text(descriptives_table(), encoding="utf-8")
    (TABLES / "descriptives_leaf.tex").write_text(leaf_descriptives_table(), encoding="utf-8")
    (TABLES / "kruskal_family.tex").write_text(kruskal_table(), encoding="utf-8")
    (TABLES / "ols_coefficients.tex").write_text(ols_table(), encoding="utf-8")
    (TABLES / "rf_importance.tex").write_text(rf_importance_table(), encoding="utf-8")
    (TABLES / "coverage.tex").write_text(coverage_table(), encoding="utf-8")
    (TABLES / "summary_macros.tex").write_text(macros(), encoding="utf-8")
    print(f"  wrote LaTeX fragments to {TABLES}/")
    write_all_tr()


def descriptives_table_tr() -> str:
    df = pd.read_csv(RESULTS / "descriptives_family.csv")
    order = {"Monarchy": 0, "Republic": 1, "Other": 2}
    df = df.sort_values("group", key=lambda s: s.map(order))
    lines = [
        r"\begin{tabular}{lrrrrrr}",
        r"\toprule",
        r"Aile & $n$ & Demokrasi & Özgürlük & İGE & Mutluluk & Yaşam \\",
        r"\midrule",
    ]
    for _, r in df.iterrows():
        fam = FAMILY_TR.get(r["group"], r["group"])
        lines.append(
            f"{_esc(fam)} & {int(r['n'])} & "
            f"{r['democracy_index_mean']:.2f} & {r['fh_total_mean']:.1f} & "
            f"{r['hdi_mean']:.3f} & {r['happiness_score_mean']:.2f} & "
            f"{r['life_expectancy_mean']:.1f} \\\\"
        )
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines)


def leaf_descriptives_table_tr() -> str:
    df = pd.read_csv(RESULTS / "descriptives_leaf.csv")
    df["label"] = df["group"].map(LEAF_LABEL_TR)
    df = df.sort_values("democracy_index_mean", ascending=False)
    lines = [
        r"\begin{tabular}{lrrrr}",
        r"\toprule",
        r"Rejim tipi & $n$ & Demokrasi & Özgürlük & İGE \\",
        r"\midrule",
    ]
    for _, r in df.iterrows():
        lines.append(
            f"{_esc(r['label'])} & {int(r['n'])} & "
            f"{r['democracy_index_mean']:.2f} & {r['fh_total_mean']:.1f} & "
            f"{r['hdi_mean']:.3f} \\\\"
        )
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines)


def kruskal_table_tr() -> str:
    df = pd.read_csv(RESULTS / "kruskal_family.csv")
    pretty = {
        "democracy_index": "Demokrasi Endeksi",
        "fh_total": "Freedom House skoru",
        "hdi": "İnsani Gelişme Endeksi",
        "happiness_score": "Mutluluk merdiveni",
        "life_expectancy": "Yaşam beklentisi",
        "gdp_per_capita_ppp": "Kişi başı GSYİH (SAGP)",
    }
    lines = [
        r"\begin{tabular}{lrr}",
        r"\toprule",
        r"Gösterge & $H$ & $p$ \\",
        r"\midrule",
    ]
    for _, r in df.iterrows():
        lines.append(
            f"{_esc(pretty.get(r['metric'], r['metric']))} & "
            f"{r['H']:.2f} & {_fmt_p(r['p_value'])} \\\\"
        )
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines)


def ols_table_tr() -> str:
    df = pd.read_csv(RESULTS / "ols_coefficients.csv")
    rename = {
        "Intercept": "Sabit (Cumhuriyet)",
        "C(family)[T.Monarchy]": "Monarşi (Cumhuriyete göre)",
        "C(family)[T.Other]": "Diğer (Cumhuriyete göre)",
        "log_gdp_per_capita": "Log kişi başı GSYİH",
    }
    lines = [
        r"\begin{tabular}{lrrr}",
        r"\toprule",
        r"Terim & Kats. & Std. hata & $p$ \\",
        r"\midrule",
    ]
    for _, r in df.iterrows():
        lines.append(
            f"{_esc(rename.get(r['term'], r['term']))} & "
            f"{r['coef']:.3f} & {r['std_err']:.3f} & {_fmt_p(r['p_value'])} \\\\"
        )
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines)


def coverage_table_tr() -> str:
    summary = json.loads((RESULTS / "summary.json").read_text(encoding="utf-8"))
    rows = [
        ("Demokrasi Endeksi", summary.get("n_democracy_index", "--"), "2024"),
        ("Freedom House skoru", summary.get("n_freedom_house", "--"), "2024"),
        ("İnsani Gelişme Endeksi", summary.get("n_hdi", "--"), "2023"),
        ("Mutluluk merdiveni", summary.get("n_happiness", "--"), "2022--2024"),
        ("Kişi başı GSYİH (SAGP)", summary.get("n_gdp", "--"), "güncel"),
        ("Yaşam beklentisi", summary.get("n_life_expectancy", "--"), "güncel"),
    ]
    lines = [
        r"\begin{tabular}{lrr}",
        r"\toprule",
        r"Gösterge & Ülke sayısı & Yıl \\",
        r"\midrule",
    ]
    for measure, n, year in rows:
        lines.append(f"{_esc(measure)} & {n} & {_esc(year)} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines)


def write_all_tr() -> None:
    TABLES_TR.mkdir(parents=True, exist_ok=True)
    (TABLES_TR / "descriptives_family.tex").write_text(
        descriptives_table_tr(), encoding="utf-8"
    )
    (TABLES_TR / "descriptives_leaf.tex").write_text(
        leaf_descriptives_table_tr(), encoding="utf-8"
    )
    (TABLES_TR / "kruskal_family.tex").write_text(kruskal_table_tr(), encoding="utf-8")
    (TABLES_TR / "ols_coefficients.tex").write_text(ols_table_tr(), encoding="utf-8")
    (TABLES_TR / "coverage.tex").write_text(coverage_table_tr(), encoding="utf-8")
    # Macros are numeric; reuse the English file.
    (TABLES_TR / "summary_macros.tex").write_text(macros(), encoding="utf-8")
    print(f"  wrote Turkish LaTeX fragments to {TABLES_TR}/")
