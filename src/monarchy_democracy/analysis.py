"""Statistical and machine-learning analysis of the master dataset."""

from __future__ import annotations

import json
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy import stats
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import adjusted_rand_score
from sklearn.model_selection import cross_val_score
from sklearn.preprocessing import StandardScaler

PROCESSED = Path("data/processed")
RESULTS = Path("results")

# Outcome metrics that capture democracy, freedom and quality of life.
METRICS: dict[str, str] = {
    "democracy_index": "Democracy Index (0-10)",
    "fh_total": "Freedom House score (0-100)",
    "hdi": "Human Development Index",
    "happiness_score": "Happiness ladder score",
    "life_expectancy": "Life expectancy (years)",
    "gdp_per_capita_ppp": "GDP per capita (PPP)",
}

# Feature set used for the multivariate / ML parts (complete-case).
FEATURES = [
    "democracy_index",
    "fh_total",
    "hdi",
    "happiness_score",
    "life_expectancy",
    "log_gdp_per_capita",
]

# Readable labels for every column used as a feature.
LABELS: dict[str, str] = {**METRICS, "log_gdp_per_capita": "GDP per capita (log)"}


def label(col: str) -> str:
    return LABELS.get(col, col)


def load_master() -> pd.DataFrame:
    return pd.read_csv(PROCESSED / "master.csv")


def group_descriptives(df: pd.DataFrame, group_col: str) -> pd.DataFrame:
    """Per-group count, mean and median for each metric."""
    rows = []
    for group, sub in df.groupby(group_col):
        row: dict[str, object] = {"group": group, "n": len(sub)}
        for metric in METRICS:
            if metric in sub.columns:
                vals = sub[metric].dropna()
                row[f"{metric}_n"] = int(vals.size)
                row[f"{metric}_mean"] = round(float(vals.mean()), 3) if vals.size else np.nan
                row[f"{metric}_median"] = (
                    round(float(vals.median()), 3) if vals.size else np.nan
                )
        rows.append(row)
    return pd.DataFrame(rows).sort_values("group").reset_index(drop=True)


def kruskal_by_metric(df: pd.DataFrame, group_col: str) -> pd.DataFrame:
    """Kruskal-Wallis test across groups for each metric."""
    rows = []
    for metric in METRICS:
        if metric not in df.columns:
            continue
        samples = [
            sub[metric].dropna().to_numpy()
            for _, sub in df.groupby(group_col)
            if sub[metric].dropna().size >= 2
        ]
        if len(samples) < 2:
            continue
        h, p = stats.kruskal(*samples)
        rows.append(
            {
                "metric": metric,
                "groups": len(samples),
                "H": round(float(h), 3),
                "p_value": float(p),
                "significant_05": bool(p < 0.05),
            }
        )
    return pd.DataFrame(rows)


def pairwise_mannwhitney(df: pd.DataFrame, group_col: str, metric: str) -> pd.DataFrame:
    """Pairwise Mann-Whitney U with Holm-Bonferroni correction for one metric."""
    groups = {
        g: sub[metric].dropna().to_numpy()
        for g, sub in df.groupby(group_col)
        if sub[metric].dropna().size >= 3
    }
    pairs = list(combinations(sorted(groups, key=str), 2))
    raw = []
    for a, b in pairs:
        u, p = stats.mannwhitneyu(groups[a], groups[b], alternative="two-sided")
        raw.append((a, b, u, p, groups[a].mean(), groups[b].mean()))

    # Holm-Bonferroni adjustment.
    order = sorted(range(len(raw)), key=lambda i: raw[i][3])
    m = len(raw)
    adj = [0.0] * m
    running = 0.0
    for rank, idx in enumerate(order):
        val = (m - rank) * raw[idx][3]
        running = max(running, val)
        adj[idx] = min(running, 1.0)

    rows = []
    for i, (a, b, u, p, ma, mb) in enumerate(raw):
        rows.append(
            {
                "metric": metric,
                "group_a": a,
                "group_b": b,
                "mean_a": round(float(ma), 3),
                "mean_b": round(float(mb), 3),
                "U": round(float(u), 1),
                "p_raw": float(p),
                "p_holm": float(adj[i]),
                "significant_05": bool(adj[i] < 0.05),
            }
        )
    return pd.DataFrame(rows)


def spearman_matrix(df: pd.DataFrame) -> pd.DataFrame:
    cols = [m for m in METRICS if m in df.columns]
    sub = df[cols].rename(columns=lambda c: METRICS[c])
    return sub.corr(method="spearman").round(3)


def ols_models(df: pd.DataFrame) -> dict[str, str]:
    """Two OLS models explaining the Democracy Index.

    Model 1: family only. Model 2: family controlling for log GDP per capita.
    Republic is the reference category.
    """
    out: dict[str, str] = {}
    data = df.dropna(subset=["democracy_index", "log_gdp_per_capita"]).copy()
    data["family"] = pd.Categorical(
        data["family"], categories=["Republic", "Monarchy", "Other"]
    )

    m1 = smf.ols("democracy_index ~ C(family)", data=data).fit()
    out["family_only"] = m1.summary().as_text()

    m2 = smf.ols(
        "democracy_index ~ C(family) + log_gdp_per_capita", data=data
    ).fit()
    out["family_plus_gdp"] = m2.summary().as_text()

    # Compact coefficient table for the paper.
    coef = pd.DataFrame(
        {
            "term": m2.params.index,
            "coef": m2.params.to_numpy().round(3),
            "std_err": m2.bse.to_numpy().round(3),
            "p_value": m2.pvalues.to_numpy(),
        }
    )
    coef.to_csv(RESULTS / "ols_coefficients.csv", index=False)
    out["r2_family_only"] = f"{m1.rsquared:.3f}"
    out["r2_family_plus_gdp"] = f"{m2.rsquared:.3f}"
    return out


def _complete_features(df: pd.DataFrame) -> pd.DataFrame:
    return df.dropna(subset=FEATURES).reset_index(drop=True)


def pca_embedding(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, np.ndarray]:
    """Standardise features and project to two principal components."""
    data = _complete_features(df)
    X = StandardScaler().fit_transform(data[FEATURES].to_numpy())
    pca = PCA(n_components=2, random_state=0)
    coords = pca.fit_transform(X)
    comp = pca.components_.copy()

    # PCA signs are arbitrary. Fix a stable orientation so the plot always reads
    # the same way: PC1 positive means more developed, PC2 positive means freer.
    flip0 = 1.0 if comp[0, FEATURES.index("hdi")] >= 0 else -1.0
    flip1 = 1.0 if comp[1, FEATURES.index("democracy_index")] >= 0 else -1.0
    coords[:, 0] *= flip0
    coords[:, 1] *= flip1
    comp[0] *= flip0
    comp[1] *= flip1

    emb = data[["iso3", "country", "family", "leaf", "regime_label"]].copy()
    emb["pc1"] = coords[:, 0]
    emb["pc2"] = coords[:, 1]
    loadings = pd.DataFrame(
        comp.T,
        columns=["pc1", "pc2"],
        index=[label(f) for f in FEATURES],
    ).round(3)
    return emb, loadings, pca.explained_variance_ratio_


def kmeans_clusters(df: pd.DataFrame, k: int = 3) -> tuple[pd.DataFrame, float]:
    """KMeans on standardised features; compare clusters to the family labels."""
    data = _complete_features(df)
    X = StandardScaler().fit_transform(data[FEATURES].to_numpy())
    km = KMeans(n_clusters=k, n_init=10, random_state=0)
    labels = km.fit_predict(X)
    data = data.copy()
    data["cluster"] = labels
    ari = adjusted_rand_score(data["family"], labels)
    return data[["iso3", "country", "family", "leaf", "cluster"]], float(ari)


def rf_family_importance(df: pd.DataFrame) -> tuple[pd.DataFrame, float]:
    """Random forest classifying family from quality metrics; CV accuracy + importance."""
    data = _complete_features(df)
    feats = [f for f in FEATURES if f != "democracy_index"]
    X = data[feats].to_numpy()
    y = data["family"].to_numpy()
    clf = RandomForestClassifier(n_estimators=400, random_state=0)
    scores = cross_val_score(clf, X, y, cv=5)
    clf.fit(X, y)
    imp = pd.DataFrame(
        {"feature": [label(f) for f in feats], "importance": clf.feature_importances_}
    ).sort_values("importance", ascending=False)
    imp["importance"] = imp["importance"].round(3)
    return imp.reset_index(drop=True), float(scores.mean())


def rf_democracy_importance(df: pd.DataFrame) -> tuple[pd.DataFrame, float]:
    """Random forest predicting the Democracy Index from socio-economic features."""
    data = _complete_features(df)
    feats = ["hdi", "happiness_score", "life_expectancy", "log_gdp_per_capita"]
    X = data[feats].to_numpy()
    y = data["democracy_index"].to_numpy()
    reg = RandomForestRegressor(n_estimators=400, random_state=0)
    scores = cross_val_score(reg, X, y, cv=5, scoring="r2")
    reg.fit(X, y)
    imp = pd.DataFrame(
        {"feature": [label(f) for f in feats], "importance": reg.feature_importances_}
    ).sort_values("importance", ascending=False)
    imp["importance"] = imp["importance"].round(3)
    return imp.reset_index(drop=True), float(scores.mean())


def regime_category_crosstab(df: pd.DataFrame) -> pd.DataFrame:
    """Share of EIU regime categories within each family (row-normalised)."""
    if "regime_type" not in df.columns:
        return pd.DataFrame()
    ct = pd.crosstab(df["family"], df["regime_type"], normalize="index").round(3)
    return ct


def run_all() -> dict:
    RESULTS.mkdir(parents=True, exist_ok=True)
    df = load_master()

    desc_family = group_descriptives(df, "family")
    desc_leaf = group_descriptives(df, "leaf")
    desc_family.to_csv(RESULTS / "descriptives_family.csv", index=False)
    desc_leaf.to_csv(RESULTS / "descriptives_leaf.csv", index=False)

    kw_family = kruskal_by_metric(df, "family")
    kw_leaf = kruskal_by_metric(df, "leaf")
    kw_family.to_csv(RESULTS / "kruskal_family.csv", index=False)
    kw_leaf.to_csv(RESULTS / "kruskal_leaf.csv", index=False)

    mw_family = pairwise_mannwhitney(df, "family", "democracy_index")
    mw_family.to_csv(RESULTS / "mannwhitney_family_democracy.csv", index=False)

    mono = df[df["is_monarchy"]]
    mw_monarchy = pairwise_mannwhitney(mono, "monarchy_type", "democracy_index")
    mw_monarchy.to_csv(RESULTS / "mannwhitney_monarchy_democracy.csv", index=False)

    corr = spearman_matrix(df)
    corr.to_csv(RESULTS / "spearman_matrix.csv")

    ols = ols_models(df)
    (RESULTS / "ols_family_only.txt").write_text(ols["family_only"], encoding="utf-8")
    (RESULTS / "ols_family_plus_gdp.txt").write_text(
        ols["family_plus_gdp"], encoding="utf-8"
    )

    emb, loadings, evr = pca_embedding(df)
    emb.to_csv(RESULTS / "pca_embedding.csv", index=False)
    loadings.to_csv(RESULTS / "pca_loadings.csv")

    clusters, ari = kmeans_clusters(df, k=3)
    clusters.to_csv(RESULTS / "kmeans_clusters.csv", index=False)

    rf_fam_imp, rf_fam_acc = rf_family_importance(df)
    rf_fam_imp.to_csv(RESULTS / "rf_family_importance.csv", index=False)

    rf_dem_imp, rf_dem_r2 = rf_democracy_importance(df)
    rf_dem_imp.to_csv(RESULTS / "rf_democracy_importance.csv", index=False)

    crosstab = regime_category_crosstab(df)
    if not crosstab.empty:
        crosstab.to_csv(RESULTS / "regime_category_crosstab.csv")

    complete = _complete_features(df)
    ols_data = df.dropna(subset=["democracy_index", "log_gdp_per_capita"])

    coverage_cols = {
        "democracy_index": "n_democracy_index",
        "fh_total": "n_freedom_house",
        "hdi": "n_hdi",
        "happiness_score": "n_happiness",
        "gdp_per_capita_ppp": "n_gdp",
        "life_expectancy": "n_life_expectancy",
    }
    coverage = {
        key: int(df[col].notna().sum()) for col, key in coverage_cols.items() if col in df
    }

    # Headline numbers for the paper.
    summary = {
        "n_countries": int(len(df)),
        "n_complete_case": int(len(complete)),
        "n_ols": int(len(ols_data)),
        "n_with_democracy_index": int(df["democracy_index"].notna().sum())
        if "democracy_index" in df
        else 0,
        "n_monarchies": int(df["is_monarchy"].sum()),
        "n_republics": int((df["family"] == "Republic").sum()),
        "n_other": int((df["family"] == "Other").sum()),
        "n_regime_leaves": int(df["leaf"].nunique()),
        **coverage,
        "family_counts": df["family"].value_counts().to_dict(),
        "leaf_counts": df["leaf"].value_counts().to_dict(),
        "n_presidential": int((df["leaf"] == "PRES").sum()),
        "n_parliamentary": int((df["leaf"] == "PARL").sum()),
        "n_ceremonial_monarchy": int((df["leaf"] == "CMC").sum()),
        "mean_democracy_by_family": df.groupby("family")["democracy_index"]
        .mean()
        .round(3)
        .to_dict()
        if "democracy_index" in df
        else {},
        "mean_democracy_by_monarchy_type": mono.groupby("monarchy_type")["democracy_index"]
        .mean()
        .round(3)
        .to_dict()
        if "democracy_index" in df
        else {},
        "ols_r2_family_only": ols["r2_family_only"],
        "ols_r2_family_plus_gdp": ols["r2_family_plus_gdp"],
        "pca_explained_variance": [round(float(x), 3) for x in evr],
        "kmeans_ari_vs_family": round(ari, 3),
        "rf_family_cv_accuracy": round(rf_fam_acc, 3),
        "rf_democracy_cv_r2": round(rf_dem_r2, 3),
    }
    (RESULTS / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(json.dumps(summary, indent=2))
    return summary
