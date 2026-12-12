"""
Report charts: one consistent, clean style for every figure saved by run_analysis.py.

Every chart has a bold left-aligned title, a short grey subtitle that says what to look
for, light gridlines only on the value axis, and value labels on the bars.
"""

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FuncFormatter, MaxNLocator, PercentFormatter

INK, MUTED, GRID = "#1F2D2A", "#5B6763", "#E3E8E5"
# One palette for the whole project: the recommended method is always deep green,
# the baseline a neutral slate, and the other two methods blue and sand.
GREEN, SAND, BLUE, SLATE, ROSE = "#2E6B4F", "#D9A148", "#4F7CAC", "#A9B4B0", "#B9584F"
METHOD_COLOURS = {
    "Category-based (baseline)": SLATE,
    "ML clustering": BLUE,
    "Rule-based": SAND,
    "Rule-based + constraints": GREEN,
}
CATEGORY_COLOURS = {
    "Fruit & vegetables": "#4E9A5B",
    "Dairy & eggs": "#5B8DB8",
    "Bakery": "#C8873A",
    "Meat & fish": "#B4544A",
    "Frozen": "#6FB3C4",
    "Drinks": "#3E6A9E",
    "Snacks & sweets": "#D8A93B",
    "Packaged food": "#8C7A5B",
    "Other": "#9AA39F",
    "Household & cleaning": "#7A4F8F",
    "Personal care": "#A56FA8",
    "Other non-food": "#6C6478",
}


def apply_style():
    plt.rcParams.update({
        "figure.facecolor": "white",
        "savefig.dpi": 200,
        "font.size": 10,
        "text.color": INK,
        "axes.labelcolor": MUTED,
        "axes.labelsize": 10,
        "axes.edgecolor": "#C9D1CD",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": False,
        "axes.axisbelow": True,
        "grid.color": GRID,
        "grid.linewidth": 0.8,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "legend.frameon": False,
        "legend.fontsize": 9,
    })


def titles(ax, title, subtitle=None):
    """Bold title on the left with an optional grey subtitle underneath."""
    ax.set_title(title, loc="left", fontsize=13, fontweight="bold", color=INK,
                 pad=26 if subtitle else 12)
    if subtitle:
        ax.annotate(subtitle, xy=(0, 1), xycoords="axes fraction", xytext=(0, 8),
                    textcoords="offset points", fontsize=9.5, color=MUTED, va="bottom")


def save(fig, path):
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def _percent_axis(axis):
    axis.set_major_formatter(PercentFormatter(100, decimals=0))


def ranked_bars(values, title, subtitle, xlabel, path, colours=None, percent=False):
    """Horizontal bars, largest at the top, with the value printed at the end of each bar."""
    values = values.iloc[::-1]
    fig, ax = plt.subplots(figsize=(8, 0.32 * len(values) + 1.4))
    bars = ax.barh(values.index, values.values, color=colours or GREEN, height=0.7)
    fmt = "{:.1f}%" if percent else "{:.0f}"
    ax.bar_label(bars, labels=[fmt.format(v) for v in values.values], padding=3,
                 fontsize=8.5, color=INK)
    ax.grid(axis="x")
    ax.set_xlabel(xlabel)
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    ax.set_xlim(0, values.max() * 1.12)
    if percent:
        _percent_axis(ax.xaxis)
    else:
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    titles(ax, title, subtitle)
    save(fig, path)


def basket_size_chart(sizes, path):
    counts = sizes.clip(upper=20).value_counts().sort_index()
    labels = [str(i) if i < 20 else "20+" for i in counts.index]
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.bar(labels, counts.values, color=GREEN, width=0.75)
    ax.grid(axis="y")
    ax.set_xlabel("Products in the basket")
    ax.set_ylabel("Baskets")
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:,.0f}"))
    single = (sizes == 1).mean() * 100
    titles(ax, "How many products are in a basket?",
           f"{single:.0f}% of baskets hold a single product, so they show no buying links")
    save(fig, path)


def threshold_chart(sensitivity, chosen, path):
    fig, ax = plt.subplots(figsize=(8, 4.5))
    colours = [GREEN, BLUE, SAND]
    for colour, (conf, rows) in zip(colours, sensitivity.groupby("min_confidence")):
        ax.plot(rows["min_support"] * 100, rows["product_pairs"], marker="o", color=colour,
                linewidth=2, label=f"Confidence ≥ {conf:.0%}")
    ax.axvline(chosen * 100, color=INK, linestyle="--", linewidth=1)
    ax.annotate("chosen", xy=(chosen * 100, ax.get_ylim()[1]), xytext=(4, -12),
                textcoords="offset points", fontsize=9, color=INK)
    ax.grid(axis="y")
    ax.set_xlabel("Minimum support (share of baskets)")
    ax.set_ylabel("Product pairs found")
    ax.xaxis.set_major_formatter(PercentFormatter(100, decimals=2))
    ax.legend(loc="upper right")
    titles(ax, "Choosing the thresholds",
           "Lower support finds more pairs but trusts rarer, less reliable patterns")
    save(fig, path)


def algorithm_chart(timing, path):
    fig, ax = plt.subplots(figsize=(8, 4.5))
    x = timing["min_support"] * 100
    ax.plot(x, timing["apriori_seconds"], marker="o", color=SAND, linewidth=2,
            label="Apriori")
    ax.plot(x, timing["fpgrowth_seconds"], marker="o", color=GREEN, linewidth=2,
            label="FP-Growth")
    ax.set_yscale("log")
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g} s"))
    ax.invert_xaxis()
    ax.grid(axis="y", which="major")
    ax.set_xlabel("Minimum support (lower = more itemsets to find)")
    ax.set_ylabel("Run time (log scale)")
    ax.xaxis.set_major_formatter(PercentFormatter(100, decimals=2))
    ax.legend(loc="upper left")
    same = "the same" if timing["same_results"].all() else "different"
    titles(ax, "Apriori vs FP-Growth run time",
           f"Both algorithms found {same} itemsets at every threshold (fastest of 3 runs)")
    save(fig, path)


def method_chart(df, value, title, subtitle, ylabel, path, error=None, percent=True):
    """Grouped bars: one group per store, one bar per method, optional error bars."""
    stores = list(df["store"].unique())
    methods = list(METHOD_COLOURS)
    width = 0.8 / len(methods)
    x = np.arange(len(stores))
    fig, ax = plt.subplots(figsize=(9, 4.8))
    top = 0
    for k, method in enumerate(methods):
        rows = df[df["method"] == method].set_index("store").reindex(stores)
        heights = rows[value].to_numpy(dtype=float)
        errors = rows[error].to_numpy(dtype=float) if error else np.zeros(len(stores))
        positions = x - 0.4 + width * (k + 0.5)
        ax.bar(positions, heights, width * 0.92, color=METHOD_COLOURS[method], label=method,
               yerr=errors if error else None, capsize=3,
               error_kw={"elinewidth": 1, "ecolor": "#59625F"})
        for xpos, h, e in zip(positions, heights, errors):
            text = f"{h:.0f}%" if percent else f"{h:.0f}"
            ax.annotate(text, xy=(xpos, h + e), xytext=(0, 3), textcoords="offset points",
                        ha="center", va="bottom", fontsize=8.5, color=INK)
        top = max(top, float(np.nanmax(heights + errors)))
    ax.set_xticks(x, stores)
    ax.tick_params(axis="x", length=0, labelsize=10)
    ax.grid(axis="y")
    ax.set_ylabel(ylabel)
    ax.set_ylim(0, (min(top * 1.18, 105) if percent else top * 1.2) or 1)
    if percent:
        _percent_axis(ax.yaxis)
    else:
        ax.yaxis.set_major_locator(MaxNLocator(integer=True))
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=4)
    titles(ax, title, subtitle)
    save(fig, path)


def usefulness_chart(metrics, path):
    shares = metrics.drop_duplicates("store").set_index("store")[
        ["useful_pct", "redundant_pct", "incompatible_pct"]
    ].iloc[::-1]
    parts = [
        ("useful_pct", "Useful", GREEN),
        ("redundant_pct", "Redundant (same category)", SAND),
        ("incompatible_pct", "Impractical (food + non-food)", ROSE),
    ]
    fig, ax = plt.subplots(figsize=(9, 3.2))
    left = np.zeros(len(shares))
    for column, label, colour in parts:
        values = shares[column].to_numpy()
        bars = ax.barh(shares.index, values, left=left, color=colour, label=label, height=0.6)
        ax.bar_label(bars, labels=[f"{v:.0f}%" for v in values], label_type="center",
                     color=INK if colour == SAND else "white", fontsize=9, fontweight="bold")
        left += values
    ax.set_xlim(0, 100)
    _percent_axis(ax.xaxis)
    ax.tick_params(axis="y", length=0, labelsize=10)
    ax.spines["left"].set_visible(False)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=3)
    titles(ax, "How many statistical pairs are usable on their own?",
           "Share of all product pairs found by association rule mining")
    save(fig, path)


def recommender_chart(summary, path):
    names = ["Most popular products\n(baseline)", "Association rules"]
    means = [summary["popularity_hit_rate_pct"], summary["rules_hit_rate_pct"]]
    stds = [summary["popularity_hit_rate_std"], summary["rules_hit_rate_std"]]
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    ax.bar(names, means, yerr=stds, capsize=4, color=[SLATE, GREEN], width=0.55,
           error_kw={"elinewidth": 1, "ecolor": INK})
    for k, (m, s) in enumerate(zip(means, stds)):
        ax.annotate(f"{m:.1f}%", xy=(k, m + s), xytext=(0, 4), textcoords="offset points",
                    ha="center", fontsize=10, fontweight="bold", color=INK)
    ax.grid(axis="y")
    ax.set_ylim(0, max(means) * 1.25)
    _percent_axis(ax.yaxis)
    ax.set_ylabel("Hidden product found in top 5")
    ax.tick_params(axis="x", length=0, labelsize=10)
    titles(ax, "Basket recommender on unseen baskets",
           "Mean of 5 random splits; error bars show the spread")
    save(fig, path)


def missed_chart(missed, path):
    top = missed.head(10).iloc[::-1]
    labels = top["item_a"] + "  +  " + top["item_b"]
    fig, ax = plt.subplots(figsize=(9, 5))
    both = ax.barh(labels, top["baskets_with_both"], color=GREEN, label="Bought both",
                   height=0.65)
    only = ax.barh(labels, top["missed_baskets"], left=top["baskets_with_both"], color=SAND,
                   label="Bought only one of the two", height=0.65)
    ax.bar_label(both, label_type="center", color="white", fontsize=8.5)
    ax.bar_label(only, label_type="center", color=INK, fontsize=8.5)
    ax.grid(axis="x")
    ax.set_xlabel("Baskets")
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=2)
    titles(ax, "Missed sales opportunities",
           "Strongest cross-category pairs: baskets that had only one of the two products")
    save(fig, path)