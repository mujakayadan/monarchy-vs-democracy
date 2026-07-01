"""Generate the figures used in the paper.

Figures are written as PDF (vector) so they stay crisp inside the LaTeX document.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from . import analysis, classify

FIGURES = Path("figures")

FAMILY_ORDER = ["Monarchy", "Republic", "Other"]
# Okabe-Ito palette: high contrast and colourblind friendly.
FAMILY_COLOR = {
    "Monarchy": "#CC79A7",  # reddish purple
    "Republic": "#0072B2",  # strong blue
    "Other": "#E69F00",  # orange
}

plt.rcParams.update(
    {
        "figure.dpi": 120,
        "savefig.bbox": "tight",
        "font.size": 11,
        "axes.titlesize": 12,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
    }
)


def _save(fig: plt.Figure, name: str) -> Path:
    FIGURES.mkdir(parents=True, exist_ok=True)
    out = FIGURES / name
    fig.savefig(out)
    # Also write a PNG preview (handy for the README and quick viewing).
    fig.savefig(out.with_suffix(".png"), dpi=150)
    plt.close(fig)
    print(f"  wrote {out}")
    return out


def democracy_by_family(df: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(6.5, 4))
    data, positions, colors = [], [], []
    for i, fam in enumerate(FAMILY_ORDER):
        vals = df.loc[df["family"] == fam, "democracy_index"].dropna()
        if vals.empty:
            continue
        data.append(vals.to_numpy())
        positions.append(i)
        colors.append(FAMILY_COLOR[fam])
        jitter = np.random.default_rng(i).normal(0, 0.06, len(vals))
        ax.scatter(
            np.full(len(vals), i) + jitter,
            vals,
            color=FAMILY_COLOR[fam],
            alpha=0.7,
            s=20,
            edgecolor="white",
            linewidth=0.4,
            zorder=3,
        )
    bp = ax.boxplot(
        data, positions=positions, widths=0.5, patch_artist=True, showfliers=False, zorder=2
    )
    for patch, color in zip(bp["boxes"], colors, strict=False):
        patch.set_facecolor(color)
        patch.set_alpha(0.35)
        patch.set_edgecolor(color)
        patch.set_linewidth(1.4)
    for med in bp["medians"]:
        med.set_color("black")
        med.set_linewidth(1.8)
    ax.set_xticks(range(len(FAMILY_ORDER)))
    ax.set_xticklabels(FAMILY_ORDER)
    ax.set_ylabel("Democracy Index (0-10)")
    ax.set_title("Democracy Index by governing family")
    _save(fig, "democracy_by_family.pdf")


def democracy_by_leaf(df: pd.DataFrame) -> None:
    order = (
        df.groupby("leaf")["democracy_index"]
        .median()
        .sort_values(ascending=True)
        .index.tolist()
    )
    fig, ax = plt.subplots(figsize=(7.5, 5))
    data, labels, colors = [], [], []
    for i, leaf in enumerate(order):
        vals = df.loc[df["leaf"] == leaf, "democracy_index"].dropna()
        if vals.empty:
            continue
        data.append(vals.to_numpy())
        labels.append(classify.LEAF_SHORT[leaf])
        fam = classify.LEAF_FAMILY[leaf]
        colors.append(FAMILY_COLOR[fam])
        jitter = np.random.default_rng(i).normal(0, 0.06, len(vals))
        ax.scatter(
            vals, np.full(len(vals), i) + jitter, color=colors[-1],
            alpha=0.7, s=18, edgecolor="white", linewidth=0.4, zorder=3,
        )
    bp = ax.boxplot(
        data, positions=range(len(data)), vert=False, widths=0.55,
        patch_artist=True, showfliers=False, zorder=2,
    )
    for patch, color in zip(bp["boxes"], colors, strict=False):
        patch.set_facecolor(color)
        patch.set_alpha(0.35)
        patch.set_edgecolor(color)
        patch.set_linewidth(1.4)
    for med in bp["medians"]:
        med.set_color("black")
        med.set_linewidth(1.8)
    ax.set_yticks(range(len(labels)))
    ax.set_yticklabels(labels)
    ax.set_xlabel("Democracy Index (0-10)")
    ax.set_title("Democracy Index by detailed regime type")
    handles = [
        plt.Line2D([0], [0], marker="o", linestyle="", color=FAMILY_COLOR[f], label=f)
        for f in FAMILY_ORDER
    ]
    ax.legend(handles=handles, loc="lower right", frameon=False)
    _save(fig, "democracy_by_leaf.pdf")


def gdp_vs_democracy(df: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    sub = df.dropna(subset=["gdp_per_capita_ppp", "democracy_index"])
    for fam in FAMILY_ORDER:
        s = sub[sub["family"] == fam]
        ax.scatter(
            s["gdp_per_capita_ppp"], s["democracy_index"],
            color=FAMILY_COLOR[fam], label=fam, alpha=0.7, s=28, edgecolor="white", linewidth=0.4,
        )
    ax.set_xscale("log")
    ax.set_xlabel("GDP per capita, PPP (log scale)")
    ax.set_ylabel("Democracy Index (0-10)")
    ax.set_title("Wealth and democracy, coloured by governing family")
    ax.legend(frameon=False)
    _save(fig, "gdp_vs_democracy.pdf")


def quality_bars(df: pd.DataFrame) -> None:
    metrics = [
        ("hdi", "Human Development Index"),
        ("happiness_score", "Happiness ladder"),
        ("life_expectancy", "Life expectancy (yrs)"),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.6))
    for ax, (col, title) in zip(axes, metrics, strict=False):
        means = df.groupby("family")[col].mean().reindex(FAMILY_ORDER).dropna()
        ax.bar(
            means.index, means.to_numpy(),
            color=[FAMILY_COLOR[f] for f in means.index], alpha=0.8,
        )
        ax.set_title(title)
        ax.set_xticks(range(len(means.index)))
        ax.set_xticklabels(means.index, rotation=20, ha="right")
        for i, v in enumerate(means.to_numpy()):
            ax.text(i, v, f"{v:.2f}", ha="center", va="bottom", fontsize=9)
    fig.suptitle("Average quality-of-life metrics by governing family")
    fig.tight_layout()
    _save(fig, "quality_bars.pdf")


def correlation_heatmap(df: pd.DataFrame) -> None:
    corr = analysis.spearman_matrix(df)
    values = corr.to_numpy()
    # Every correlation here is positive, so a diverging scale centred on zero
    # wastes half its range. Use a sequential map scaled to the real data range.
    vmin = float(np.floor(values.min() * 20) / 20)  # round down to nearest 0.05
    vmax = 1.0
    cmap = plt.get_cmap("viridis")

    fig, ax = plt.subplots(figsize=(6.8, 5.6))
    im = ax.imshow(values, cmap=cmap, vmin=vmin, vmax=vmax)
    ax.set_xticks(range(len(corr.columns)))
    ax.set_xticklabels(corr.columns, rotation=40, ha="right", fontsize=9)
    ax.set_yticks(range(len(corr.index)))
    ax.set_yticklabels(corr.index, fontsize=9)
    for i in range(len(corr.index)):
        for j in range(len(corr.columns)):
            v = values[i, j]
            norm = (v - vmin) / (vmax - vmin) if vmax > vmin else 0.0
            ax.text(
                j, i, f"{v:.2f}", ha="center", va="center",
                fontsize=8, color="white" if norm < 0.6 else "black",
            )
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="Spearman rho")
    ax.set_title("Correlations among democracy, freedom and quality metrics")
    _save(fig, "correlation_heatmap.pdf")


SHORT_LOADING_LABEL = {
    "Democracy Index (0-10)": "Democracy",
    "Freedom House score (0-100)": "Freedom House",
    "Human Development Index": "HDI",
    "Happiness ladder score": "Happiness",
    "Life expectancy (years)": "Life exp.",
    "GDP per capita (log)": "GDP (log)",
}


def _spread_labels(points: np.ndarray, min_dist: float = 0.42, iters: int = 300) -> np.ndarray:
    """Nudge label anchor points apart so they stop overlapping."""
    pts = points.astype(float).copy()
    for _ in range(iters):
        moved = False
        for i in range(len(pts)):
            for j in range(i + 1, len(pts)):
                delta = pts[i] - pts[j]
                dist = float(np.hypot(*delta))
                if dist < min_dist:
                    if dist < 1e-6:
                        delta = np.array([0.01, 0.01])
                        dist = float(np.hypot(*delta))
                    push = (min_dist - dist) / 2.0
                    step = delta / dist * push
                    pts[i] += step
                    pts[j] -= step
                    moved = True
        if not moved:
            break
    return pts


def pca_scatter(df: pd.DataFrame) -> None:
    emb, loadings, evr = analysis.pca_embedding(df)
    fig, (axL, axR) = plt.subplots(1, 2, figsize=(11, 5.2))

    # Left panel: the countries themselves.
    for fam in FAMILY_ORDER:
        s = emb[emb["family"] == fam]
        axL.scatter(
            s["pc1"], s["pc2"], color=FAMILY_COLOR[fam], label=fam, alpha=0.75,
            s=30, edgecolor="white", linewidth=0.4,
        )
    axL.axhline(0, color="grey", linewidth=0.6, alpha=0.5)
    axL.axvline(0, color="grey", linewidth=0.6, alpha=0.5)
    axL.set_xlabel(f"PC1 ({evr[0] * 100:.0f}% variance): more developed \u2192")
    axL.set_ylabel(f"PC2 ({evr[1] * 100:.0f}% variance): freer \u2192")
    axL.set_title("Countries by governing family")
    axL.legend(frameon=False, loc="lower left")

    # Right panel: the variable loadings, on their own clean axes.
    theta = np.linspace(0, 2 * np.pi, 200)
    axR.plot(np.cos(theta), np.sin(theta), color="grey", linewidth=0.8, alpha=0.4)
    axR.axhline(0, color="grey", linewidth=0.6, alpha=0.5)
    axR.axvline(0, color="grey", linewidth=0.6, alpha=0.5)

    tips = []
    for name, row in loadings.iterrows():
        x, y = float(row["pc1"]), float(row["pc2"])
        axR.annotate(
            "", xy=(x, y), xytext=(0, 0),
            arrowprops={"arrowstyle": "-|>", "color": "#444444", "lw": 1.5},
        )
        tips.append((x, y, SHORT_LOADING_LABEL.get(str(name), str(name))))

    anchors = _spread_labels(np.array([[x * 1.25, y * 1.25] for x, y, _ in tips]))
    for (x, y, lbl), (lx, ly) in zip(tips, anchors, strict=False):
        axR.plot([x, lx], [y, ly], color="grey", linewidth=0.5, alpha=0.5)
        axR.text(
            lx, ly, lbl, fontsize=8.5, ha="center", va="center",
            bbox={"boxstyle": "round,pad=0.18", "fc": "white", "ec": "none", "alpha": 0.85},
        )
    axR.set_xlim(-1.5, 1.5)
    axR.set_ylim(-1.5, 1.5)
    axR.set_aspect("equal")
    axR.set_xlabel("PC1 loading")
    axR.set_ylabel("PC2 loading")
    axR.set_title("How each measure points")

    fig.suptitle("Countries in freedom and quality space (PCA)")
    fig.tight_layout()
    _save(fig, "pca_scatter.pdf")


def make_all() -> None:
    df = analysis.load_master()
    democracy_by_family(df)
    democracy_by_leaf(df)
    gdp_vs_democracy(df)
    quality_bars(df)
    correlation_heatmap(df)
    pca_scatter(df)
