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


def macros() -> str:
    summary = json.loads((RESULTS / "summary.json").read_text(encoding="utf-8"))
    fam = summary["mean_democracy_by_family"]
    mon = summary["mean_democracy_by_monarchy_type"]

    def g(d: dict, key: str) -> str:
        v = d.get(key)
        return f"{v:.2f}" if isinstance(v, (int, float)) else "--"

    cmds = {
        "nCountries": summary["n_countries"],
        "nMonarchies": summary["n_monarchies"],
        "nDemocracyIndex": summary["n_with_democracy_index"],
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
    (TABLES / "summary_macros.tex").write_text(macros(), encoding="utf-8")
    print(f"  wrote LaTeX fragments to {TABLES}/")
