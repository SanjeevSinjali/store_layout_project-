"""
Store Layout Planner: interactive dashboard.

Run with:
    streamlit run app.py
"""

import html
import tempfile
from collections import Counter
from pathlib import Path

import networkx as nx
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.categories import build_category_table
from src.data import basket_sizes, dataset_summary, item_support, load_transactions
from src.evaluation import (
    METHOD_ORDER,
    evaluate_store,
    layout_table,
    missed_opportunities,
    run_all_scenarios,
    run_train_test,
    top_non_obvious_pairs,
)
from src.mining import compare_algorithms, mine_rules, rules_to_pairs
from src.placement import SCENARIOS, StoreConfig, explain_item, zone_gap
from src.recommender import recommend

DEFAULT_DATA = Path("data/groceries.csv")
SAVED_ALGORITHM_RESULTS = Path("outputs/tables/algorithm_comparison.csv")

INK, MUTED, LINE = "#1F2D2A", "#5B6763", "#DDE3E0"
# One palette for the whole project: the recommended method is always deep green,
# the baseline a neutral slate, and the other two methods blue and sand.
GREEN, SAND, BLUE, SLATE, ROSE = "#2E6B4F", "#D9A148", "#4F7CAC", "#A9B4B0", "#B9584F"
GREY, ICE = "#9AA39F", "#5FA8C2"
METHOD_COLOURS = dict(zip(METHOD_ORDER, [SLATE, BLUE, SAND, GREEN]))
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
METHOD_NOTES = {
    "Category-based (baseline)": (
        "Products grouped by category only, as most stores do today. "
        "No purchase data is used."
    ),
    "ML clustering": (
        "Spectral clustering (unsupervised machine learning) groups products that are "
        "bought together. Food and non-food are kept apart."
    ),
    "Rule-based": (
        "Greedy placement using buying links only, strongest pairs first, "
        "with no practical rules."
    ),
    "Rule-based + constraints": (
        "Greedy placement plus four practical rules: food and non-food apart, best sellers "
        "at the back, same-category pairs ignored, and all frozen products in one freezer zone."
    ),
}
STORE_NAMES = {"small": "Small store", "large": "Large store", "custom": "Custom store"}
SHORT_STORE = {
    "Small departmental store": "Small store",
    "Larger departmental store": "Large store",
}
SHORT_METHOD = {
    "Category-based (baseline)": "Category baseline",
    "ML clustering": "ML clustering",
    "Rule-based": "Rule-based",
    "Rule-based + constraints": "Rule-based + constraints",
}

st.set_page_config(page_title="Store Layout Planner", page_icon="🛒", layout="wide")

st.markdown(
    f"""
<style>
.block-container {{ padding-top: 2.2rem; padding-bottom: 3rem; max-width: 1200px; }}
h1, h2, h3 {{ color: {INK}; letter-spacing: -0.01em; }}
.page-intro {{ color: {MUTED}; font-size: 1.02rem; margin: -0.4rem 0 1.4rem 0;
               max-width: 760px; }}
.cards {{ display: grid; gap: 16px; margin: 0 0 1.2rem 0; align-items: stretch; }}
.card {{ background: #FFFFFF; border: 1px solid {LINE}; border-radius: 10px;
         padding: 16px 18px; color: {INK}; display: flex; flex-direction: column; }}
.card .label {{ font-size: 0.85rem; color: {MUTED}; line-height: 1.3; }}
.card .value {{ font-size: 1.85rem; font-weight: 700; color: {INK}; line-height: 1.2;
                margin-top: 6px; }}
.card .note {{ font-size: 0.8rem; color: {MUTED}; margin-top: auto; padding-top: 8px;
               line-height: 1.35; }}
.card .note.up {{ color: {GREEN}; font-weight: 600; }}
.card .num {{ display: inline-flex; align-items: center; justify-content: center;
              width: 28px; height: 28px; border-radius: 50%; background: {GREEN};
              color: #FFFFFF; font-weight: 600; font-size: 0.85rem; }}
.card .title {{ font-size: 1.02rem; font-weight: 700; color: {INK}; margin: 12px 0 6px 0; }}
.card .text {{ font-size: 0.9rem; color: {MUTED}; line-height: 1.5; }}
@media (max-width: 900px) {{
  .cards {{ grid-template-columns: repeat(2, minmax(0, 1fr)) !important; }}
}}
.finding {{ background: #FFFFFF; border: 1px solid {LINE}; border-left: 5px solid {GREEN};
            border-radius: 6px; padding: 14px 18px; color: {INK}; margin: 6px 0 14px 0; }}
.finding b {{ color: {GREEN}; }}
.floor {{ display: grid; gap: 10px; background: #E9EDEB; padding: 14px;
          border: 2px solid {INK}; border-radius: 6px; }}
.zone {{ background: #FFFFFF; color: {INK}; border: 1px solid {LINE};
         border-top: 5px solid {GREEN}; border-radius: 6px; padding: 12px 14px;
         display: flex; flex-direction: column; }}
.zone.non_food {{ border-top-color: {BLUE}; }}
.zone.freezer {{ border-top-color: {ICE}; }}
.zone-head {{ display: flex; justify-content: space-between; align-items: center; gap: 8px; }}
.zone-title {{ font-size: 1rem; font-weight: 700; color: {INK}; }}
.badge {{ font-size: 0.72rem; font-weight: 600; padding: 2px 9px; border-radius: 10px;
          white-space: nowrap; }}
.badge.food {{ background: #E6F0EA; color: {GREEN}; }}
.badge.freezer {{ background: #E2F0F5; color: #2C6E86; }}
.badge.non_food {{ background: #E6ECF4; color: {BLUE}; }}
.zone .meta {{ font-size: 0.8rem; color: {MUTED}; margin: 3px 0 8px 0; }}
.mix {{ display: flex; gap: 2px; height: 6px; border-radius: 3px; overflow: hidden;
        margin: 0 0 10px 0; }}
.mix span {{ display: block; height: 100%; }}
.chip {{ display: inline-flex; align-items: center; font-size: 0.76rem;
         padding: 2px 8px 2px 6px; margin: 2px 3px 2px 0; border-radius: 10px;
         background: #EEF3F0; color: {INK}; }}
.dot {{ display: inline-block; width: 8px; height: 8px; border-radius: 50%;
        margin-right: 5px; flex: none; }}
.chip.staple {{ background: {SAND}; color: {INK}; font-weight: 600; }}
.zone details {{ margin-top: auto; padding-top: 8px; font-size: 0.8rem; color: {MUTED}; }}
.zone summary {{ cursor: pointer; color: {GREEN}; font-weight: 600; }}
.zone .group {{ margin: 6px 0 0 0; line-height: 1.45; }}
.zone .group b {{ color: {INK}; font-weight: 600; }}
.floor-label {{ font-size: 0.78rem; color: {MUTED}; text-transform: uppercase;
                letter-spacing: 0.06em; margin: 0 0 4px 2px; }}
.entrance {{ display: inline-block; padding: 4px 18px; background: {INK}; color: #FFFFFF;
             font-size: 0.8rem; border-radius: 0 0 4px 4px; letter-spacing: 0.04em; }}
.legend {{ display: flex; flex-wrap: wrap; align-items: center; gap: 6px 18px;
           margin-top: 10px; font-size: 0.8rem; color: {MUTED}; }}
.legend .heading {{ font-weight: 700; color: {INK}; text-transform: uppercase;
                    letter-spacing: 0.05em; font-size: 0.72rem; min-width: 84px; }}
.legend .item {{ display: inline-flex; align-items: center; gap: 6px; }}
.legend .dot {{ margin: 0; }}
.legend .swatch {{ display: inline-block; width: 18px; height: 5px; border-radius: 3px; }}
.legend .chip {{ margin: 0; }}
.legend .swatch.square {{ width: 12px; height: 12px; border-radius: 3px; }}
.method-key {{ background: #FFFFFF; border: 1px solid {LINE}; border-radius: 8px;
               padding: 10px 14px; margin: 0 0 1rem 0; font-size: 0.85rem; color: {INK}; }}
.reason {{ border-left: 4px solid {SAND}; background: #FBF6EC; color: {INK};
           padding: 12px 16px; border-radius: 2px; }}
.tip {{ background: #FFFFFF; border: 1px solid {LINE}; border-radius: 6px;
        padding: 12px 16px; margin-bottom: 10px; color: {INK}; }}
.tip .rank {{ color: {GREEN}; font-weight: 700; margin-right: 6px; }}
.tip .status {{ display: block; margin-top: 4px; font-size: 0.85rem; color: {MUTED}; }}
.footer {{ color: {MUTED}; font-size: 0.8rem; }}
</style>
""",
    unsafe_allow_html=True,
)


# ---------- data and analysis (cached, so pages switch instantly) ----------


@st.cache_data(show_spinner=False)
def load_data(file_bytes):
    if file_bytes is None:
        return load_transactions(DEFAULT_DATA)
    with tempfile.NamedTemporaryFile(delete=False, suffix=".csv") as tmp:
        tmp.write(file_bytes)
    return load_transactions(tmp.name)


@st.cache_data(show_spinner="Finding product relationships and building layouts ...")
def analyse(file_bytes, min_support, min_confidence):
    transactions = load_data(file_bytes)
    support = item_support(transactions)
    categories = build_category_table(support.index)
    rules = mine_rules(transactions, min_support, min_confidence)
    pairs = rules_to_pairs(rules)
    layouts, metrics, comparisons = run_all_scenarios(
        support, pairs, categories, SCENARIOS
    )
    return {
        "transactions": transactions,
        "support": support,
        "categories": categories,
        "rules": rules,
        "pairs": pairs,
        "layouts": layouts,
        "metrics": metrics,
        "comparisons": comparisons,
    }


@st.cache_data(show_spinner="Testing on unseen customers (5 random splits) ...")
def train_test(file_bytes, min_support, min_confidence):
    transactions = load_data(file_bytes)
    categories = build_category_table(item_support(transactions).index)
    return run_train_test(
        transactions, categories, SCENARIOS, min_support, min_confidence
    )


@st.cache_data(show_spinner="Building layouts for your store ...")
def custom_store(file_bytes, min_support, min_confidence, n_items, rows, cols):
    result = analyse(file_bytes, min_support, min_confidence)
    config = StoreConfig("custom", "Custom store", n_items, rows, cols)
    return evaluate_store(
        result["support"], result["pairs"], result["categories"], config
    )


@st.cache_data(show_spinner="Timing Apriori and FP-Growth ...")
def algorithm_timing(file_bytes):
    if file_bytes is None and SAVED_ALGORITHM_RESULTS.exists():
        return pd.read_csv(SAVED_ALGORITHM_RESULTS)  # saved by run_analysis.py
    return compare_algorithms(load_data(file_bytes))


@st.cache_data(show_spinner=False)
def missed(file_bytes, min_support, min_confidence):
    result = analyse(file_bytes, min_support, min_confidence)
    return missed_opportunities(
        result["transactions"], result["pairs"], result["categories"]
    )


# ---------- small helpers ----------


def page_header(title, intro):
    st.title(title)
    st.markdown(f'<p class="page-intro">{intro}</p>', unsafe_allow_html=True)


def cards(items, columns=None):
    """
    A row of equal-height number cards. Each item is (label, value, note); the note is
    optional small text under the value. Plain HTML grid, so every card in a row is
    exactly the same height whatever the length of its text.
    """
    html_cards = []
    for item in items:
        label, value, note = (list(item) + [""])[:3]
        note_class = "note up" if str(note).startswith("+") else "note"
        html_cards.append(
            f'<div class="card"><div class="label">{html.escape(label)}</div>'
            f'<div class="value">{html.escape(str(value))}</div>'
            f'<div class="{note_class}">{html.escape(str(note))}</div></div>'
        )
    cols = columns or len(items)
    grid = f"grid-template-columns: repeat({cols}, minmax(0, 1fr));"
    st.markdown(
        f'<div class="cards" style="{grid}">{"".join(html_cards)}</div>',
        unsafe_allow_html=True,
    )


def download(df, label, file_name, key):
    st.download_button(
        label,
        df.to_csv(index=False).encode("utf-8"),
        file_name,
        "text/csv",
        key=key,
        icon=":material/download:",
    )


def style(fig, height=380, legend=True):
    """One clean look for every chart: left-aligned title, legend below, light grid."""
    fig.update_layout(
        template="plotly_white",
        height=height,
        font={"family": "Source Sans Pro, sans-serif", "size": 13, "color": INK},
        title={
            "x": 0,
            "xanchor": "left",
            "y": 0.97,
            "yanchor": "top",
            "font": {"size": 17, "color": INK},
        },
        margin={"l": 10, "r": 20, "t": 60, "b": 10},
        legend={
            "orientation": "h",
            "x": 0,
            "xanchor": "left",
            "y": -0.16,
            "yanchor": "top",
            "title": None,
            "font": {"size": 12},
        },
        showlegend=legend,
        hoverlabel={"bgcolor": "#FFFFFF", "font_size": 12},
        uniformtext={"minsize": 9, "mode": "hide"},
        bargap=0.25,
    )
    fig.update_xaxes(
        showgrid=False, linecolor="#C9D1CD", ticks="", title_font_color=MUTED
    )
    fig.update_yaxes(
        gridcolor="#E9EDEB", zeroline=False, linecolor="#C9D1CD", title_font_color=MUTED
    )
    return fig


def ranked_bar(values, title, xlabel, percent=False, colours=None):
    """Horizontal bars, largest at the top, with values at the end of each bar."""
    values = values.iloc[::-1]
    fig = go.Figure(
        go.Bar(
            x=values.values,
            y=values.index,
            orientation="h",
            marker_color=colours or GREEN,
            text=[f"{v:.1f}%" if percent else f"{v:.0f}" for v in values.values],
            textposition="outside",
            cliponaxis=False,
            hovertemplate="%{y}: %{text}<extra></extra>",
        )
    )
    fig.update_layout(title=title, xaxis_title=xlabel)
    fig = style(fig, 28 * len(values) + 120, legend=False)
    fig.update_xaxes(
        showgrid=True,
        gridcolor="#E9EDEB",
        ticksuffix="%" if percent else "",
        range=[0, values.max() * 1.15],
    )
    fig.update_yaxes(showgrid=False)
    return fig


def choose(label, options, default, key, format_func=str):
    """A segmented control that always returns a value."""
    value = st.segmented_control(
        label, options, default=default, format_func=format_func, key=key
    )
    return value if value is not None else default


def readable_pairs(df):
    out = df.copy()
    out["category_a"] = out["item_a"].map(cats)
    out["category_b"] = out["item_b"].map(cats)
    out["support"] = (out["support"] * 100).round(2)
    out["conf_a_to_b"] = (out["conf_a_to_b"] * 100).round(1)
    out["conf_b_to_a"] = (out["conf_b_to_a"] * 100).round(1)
    out["lift"] = out["lift"].round(2)
    out = out.rename(
        columns={
            "item_a": "Product A",
            "category_a": "Category A",
            "item_b": "Product B",
            "category_b": "Category B",
            "lift": "Lift",
            "support": "Bought together (% of baskets)",
            "conf_a_to_b": "A → B confidence (%)",
            "conf_b_to_a": "B → A confidence (%)",
        }
    )
    return out[
        [
            "Product A",
            "Category A",
            "Product B",
            "Category B",
            "Lift",
            "Bought together (% of baskets)",
            "A → B confidence (%)",
            "B → A confidence (%)",
        ]
    ]


def method_chart(df, value, title, ylabel, error=None, percent=True):
    """
    Grouped bars (one group per store, one bar per method). Each value is written just
    above its bar, or above the top of its error bar, so labels never overlap the bars.
    The colours are explained once per page by method_legend(), not inside each chart.
    """
    stores = list(df["store"].unique())
    width = 0.8 / len(METHOD_ORDER)
    suffix = "%" if percent else ""
    fig = go.Figure()
    top = 0.0
    for k, method in enumerate(METHOD_ORDER):
        rows = df[df["method"] == method].set_index("store").reindex(stores)
        heights = rows[value].astype(float).tolist()
        errors = (
            rows[error].astype(float).fillna(0).tolist()
            if error
            else [0.0] * len(stores)
        )
        xs = [i - 0.4 + width * (k + 0.5) for i in range(len(stores))]
        fig.add_trace(
            go.Bar(
                x=xs,
                y=heights,
                width=width * 0.88,
                name=method,
                marker={"color": METHOD_COLOURS[method], "line": {"width": 0}},
                error_y={
                    "type": "data",
                    "array": errors,
                    "visible": bool(error),
                    "color": "#59625F",
                    "thickness": 1.2,
                    "width": 4,
                },
                hovertemplate=method + "<br>%{y:.1f}" + suffix + "<extra></extra>",
            )
        )
        tops = [h + e for h, e in zip(heights, errors)]
        fig.add_trace(
            go.Scatter(
                x=xs,
                y=tops,
                mode="text",
                text=[f"{h:.0f}{suffix}" for h in heights],
                textposition="top center",
                textfont={"size": 12, "color": INK},
                showlegend=False,
                hoverinfo="skip",
            )
        )
        top = max(top, *tops)
    fig.update_layout(title=title, barmode="overlay")
    fig = style(fig, 400, legend=False)
    fig.update_xaxes(
        tickvals=list(range(len(stores))),
        ticktext=[SHORT_STORE.get(s, s) for s in stores],
        range=[-0.55, len(stores) - 0.45],
        tickfont={"size": 13},
    )
    fig.update_yaxes(title=ylabel, ticksuffix=suffix, range=[0, max(top * 1.18, 1)])
    if not percent and top <= 12:
        fig.update_yaxes(dtick=1)  # whole numbers for counts of zones
    return fig


def method_legend():
    """One shared colour key for every method chart on a page."""
    items = "".join(
        f'<span class="item"><span class="swatch square" style="background:{colour}">'
        f"</span>{html.escape(method)}</span>"
        for method, colour in METHOD_COLOURS.items()
    )
    st.markdown(
        f'<div class="legend method-key"><span class="heading">Methods</span>'
        f"{items}</div>",
        unsafe_allow_html=True,
    )


# ---------- sidebar settings ----------

with st.sidebar:
    with st.expander("Analysis settings", icon=":material/tune:"):
        min_support = st.slider(
            "Minimum support",
            0.002,
            0.02,
            0.005,
            0.001,
            format="%.3f",
            help="A pair must appear in at least this share of all baskets.",
        )
        min_confidence = st.slider(
            "Minimum confidence",
            0.05,
            0.5,
            0.10,
            0.05,
            help="When a customer buys A, how often they also buy B.",
        )
        upload = st.file_uploader(
            "Your own transaction data (CSV)",
            type="csv",
            help="One basket per line, products separated by commas.",
        )
    st.markdown(
        '<p class="footer">Final year project · Product placement and store layout '
        "optimisation with machine learning</p>",
        unsafe_allow_html=True,
    )

file_bytes = upload.getvalue() if upload else None
if file_bytes is None and not DEFAULT_DATA.exists():
    st.title("Store Layout Planner")
    st.info(
        "Put groceries.csv in the data folder, or upload a CSV under Analysis settings."
    )
    st.stop()

try:
    res = analyse(file_bytes, min_support, min_confidence)
except (
    ValueError,
    KeyError,
    OSError,
    UnicodeDecodeError,
) as err:  # e.g. a bad CSV file
    st.error(f"The data could not be analysed: {err}")
    st.stop()

if res["pairs"].empty:
    st.warning(
        "No product pairs pass these thresholds. Lower them under Analysis settings."
    )
    st.stop()

support, pairs, cat_table = res["support"], res["pairs"], res["categories"]
cats = dict(zip(cat_table["item"], cat_table["category"]))
metrics = res["metrics"]


# ---------- page: overview ----------


def overview_page():
    page_header(
        "Store Layout Planner",
        "A machine learning system that finds which products customers buy together and "
        "turns those patterns into a practical store layout, so customers buy more in one "
        "visit. Built for small and large departmental stores.",
    )
    summary_t, test_results, _ = train_test(file_bytes, min_support, min_confidence)

    cards(
        [
            (
                "Shopping baskets analysed",
                f"{len(res['transactions']):,}",
                "Groceries dataset",
            ),
            (
                "Product pairs discovered",
                len(pairs),
                "Bought together more than chance",
            ),
            (
                "Patterns confirmed",
                f"{summary_t['rules_confirmed_pct']}%",
                "Still hold for new customers",
            ),
            (
                "Recommender hit rate",
                f"{summary_t['rules_hit_rate_pct']}%",
                "Next product found in top 5",
            ),
        ]
    )

    st.subheader("How it works")
    steps = [
        (
            "1",
            "Discover patterns",
            (
                "FP-Growth association rule mining finds products that are bought together "
                "more often than chance."
            ),
        ),
        (
            "2",
            "Build the layout",
            (
                "Products are assigned to store zones, strongest pairs first, with four "
                "practical rules for food, non-food, best sellers and freezers."
            ),
        ),
        (
            "3",
            "Compare methods",
            (
                "Four layouts are compared, including ML clustering and a category-only "
                "baseline."
            ),
        ),
        (
            "4",
            "Test on new customers",
            (
                "Patterns are learned from 80% of baskets and tested on the unseen 20%, "
                "repeated over 5 random splits."
            ),
        ),
    ]
    step_cards = "".join(
        f'<div class="card"><span class="num">{num}</span>'
        f'<div class="title">{title}</div><div class="text">{text}</div></div>'
        for num, title, text in steps
    )
    grid = "grid-template-columns: repeat(4, minmax(0, 1fr));"
    st.markdown(
        f'<div class="cards" style="{grid}">{step_cards}</div>', unsafe_allow_html=True
    )

    st.subheader("Key findings")
    large = test_results[test_results["store"] == SCENARIOS["large"].name].set_index(
        "method"
    )
    best = large.loc["Rule-based + constraints", "test_useful_pairs_close_pct"]
    base = large.loc["Category-based (baseline)", "test_useful_pairs_close_pct"]
    usable = metrics.iloc[0]
    unusable = round(usable["redundant_pct"] + usable["incompatible_pct"], 1)
    mixed = int(metrics[(metrics["method"] == "Rule-based")]["mixed_zones"].max())
    findings = [
        (
            f"In the larger store, the constrained layout places <b>{best}%</b> of useful "
            f"product pairs close together for new customers, compared with <b>{base}%</b> "
            "for a category-only layout (average of 5 splits)."
        ),
        (
            f"About <b>{unusable}%</b> of the statistical pairs are not usable on their "
            "own: they are either already shelved together or mix food with non-food."
        ),
        (
            f"Without practical rules, up to <b>{mixed}</b> zones mix food and non-food "
            "products. With them, none do, and all frozen products share one freezer zone."
        ),
        (
            "The basket recommender finds the customer's next product in "
            f"<b>{summary_t['rules_hit_rate_pct']}%</b> of new baskets, compared with "
            f"<b>{summary_t['popularity_hit_rate_pct']}%</b> when simply suggesting the "
            "most popular products."
        ),
        (
            "The bigger the store, the more data-driven placement helps. A small mart "
            "gains most from a few targeted moves; a large store from the full layout."
        ),
    ]
    for text in findings:
        st.markdown(f'<div class="finding">{text}</div>', unsafe_allow_html=True)


# ---------- page: data ----------


def data_page():
    page_header(
        "Data",
        "The Groceries dataset: one month of real shopping baskets from a "
        "grocery store. Each basket is one customer visit.",
    )
    summary = dataset_summary(res["transactions"])
    cards(
        [
            ("Shopping baskets", f"{summary['baskets']:,}", "One basket = one visit"),
            ("Different products", summary["unique_products"], "Product types sold"),
            ("Average basket", summary["average_basket_size"], "Products per visit"),
            (
                "Single-product baskets",
                f"{summary['single_item_baskets_pct']}%",
                "Show no buying links",
            ),
        ]
    )

    left, right = st.columns(2)
    with left, st.container(border=True):
        fig = ranked_bar(
            support.head(15) * 100,
            "Most frequently bought products",
            "Share of baskets",
            percent=True,
        )
        st.plotly_chart(fig, key="top_products")
    with right, st.container(border=True):
        sizes = (
            basket_sizes(res["transactions"]).clip(upper=20).value_counts().sort_index()
        )
        labels = [str(i) if i < 20 else "20+" for i in sizes.index]
        fig = go.Figure(
            go.Bar(
                x=labels,
                y=sizes.values,
                marker_color=GREEN,
                hovertemplate="%{x} products: %{y:,} baskets<extra></extra>",
            )
        )
        fig.update_layout(
            title="How many products are in a basket?",
            xaxis_title="Products in the basket",
            yaxis_title="Baskets",
        )
        fig = style(fig, 28 * 15 + 120, legend=False)
        fig.update_xaxes(type="category")
        st.plotly_chart(fig, key="basket_sizes")

    with st.container(border=True):
        counts = cat_table["category"].value_counts()
        fig = ranked_bar(
            counts,
            "Products per category",
            "Number of products",
            colours=[CATEGORY_COLOURS.get(c, GREY) for c in counts.index[::-1]],
        )
        st.plotly_chart(fig, key="categories")

    with st.expander(
        "All products and their categories", icon=":material/inventory_2:"
    ):
        products = cat_table.assign(
            share_of_baskets_pct=cat_table["item"].map(support * 100).round(2)
        ).sort_values("share_of_baskets_pct", ascending=False)
        st.dataframe(products, hide_index=True, height=320)
        download(products, "Download products", "products.csv", "dl_products")

    with st.expander("Raw shopping baskets", icon=":material/shopping_basket:"):
        search = st.text_input(
            "Show only baskets containing", placeholder="e.g. yogurt"
        )
        baskets = pd.DataFrame(
            {
                "basket": range(1, len(res["transactions"]) + 1),
                "products": [", ".join(b) for b in res["transactions"]],
                "number_of_products": [len(b) for b in res["transactions"]],
            }
        )
        if search.strip():
            baskets = baskets[
                baskets["products"].str.contains(search.strip().lower(), regex=False)
            ]
        st.caption(f"{len(baskets):,} baskets")
        st.dataframe(baskets, hide_index=True, height=320)
        download(baskets, "Download baskets", "baskets.csv", "dl_baskets")


# ---------- page: product relationships ----------


def label_sides(pos, sizes, priority, width=1050, height=680):
    """
    Pick a side (above, below, right or left) for each product label so that no two
    labels overlap each other or a dot. Busier products are labelled first. If no side
    is free, the label is left out and the name still shows when hovering over the dot.
    """
    xs = [p[0] for p in pos.values()]
    ys = [p[1] for p in pos.values()]
    x_span = (max(xs) - min(xs)) or 1
    y_span = (max(ys) - min(ys)) or 1

    def to_px(node):
        x, y = pos[node]
        return (x - min(xs)) / x_span * width, (y - min(ys)) / y_span * height

    def overlaps(a, b):
        return a[0] < b[2] and b[0] < a[2] and a[1] < b[3] and b[1] < a[3]

    dots = {}
    for node in pos:
        x, y = to_px(node)
        r = sizes[node] / 2
        dots[node] = (x - r, y - r, x + r, y + r)
    taken = list(dots.values())

    chosen = {}
    for node in priority:
        x, y = to_px(node)
        r = sizes[node] / 2 + 2
        w, h = 6.0 * len(node) + 4, 14
        sides = {
            "top center": (x - w / 2, y + r, x + w / 2, y + r + h),
            "bottom center": (x - w / 2, y - r - h, x + w / 2, y - r),
            "middle right": (x + r, y - h / 2, x + r + w, y + h / 2),
            "middle left": (x - r - w, y - h / 2, x - r, y + h / 2),
        }
        for side, box in sides.items():
            if all(not overlaps(box, t) for t in taken if t is not dots[node]):
                taken.append(box)
                chosen[node] = side
                break
    return chosen


def network_figure(top_pairs):
    graph = nx.Graph()
    for p in top_pairs.itertuples():
        graph.add_edge(p.item_a, p.item_b, weight=p.lift)
    # Kamada-Kawai spreads the products evenly, which keeps the labels readable
    pos = nx.kamada_kawai_layout(nx.Graph(graph.edges()))
    sizes = {n: 10 + 40 * support[n] for n in graph.nodes}
    priority = sorted(graph.nodes, key=lambda n: (-graph.degree(n), -support[n]))
    sides = label_sides(pos, sizes, priority)
    max_lift = top_pairs["lift"].max()

    fig = go.Figure()
    for p in top_pairs.itertuples():
        (x0, y0), (x1, y1) = pos[p.item_a], pos[p.item_b]
        fig.add_trace(
            go.Scatter(
                x=[x0, x1],
                y=[y0, y1],
                mode="lines",
                hoverinfo="skip",
                showlegend=False,
                line={"width": 1 + 4 * p.lift / max_lift, "color": "#C5CEC9"},
            )
        )
    for category in sorted({cats[n] for n in graph.nodes}):
        nodes = [n for n in graph.nodes if cats[n] == category]
        fig.add_trace(
            go.Scatter(
                x=[pos[n][0] for n in nodes],
                y=[pos[n][1] for n in nodes],
                mode="markers+text",
                name=category,
                text=[n if n in sides else "" for n in nodes],
                textposition=[sides.get(n, "top center") for n in nodes],
                textfont={"size": 11, "color": INK},
                hovertext=nodes,
                hovertemplate="%{hovertext}<extra>" + category + "</extra>",
                marker={
                    "size": [sizes[n] for n in nodes],
                    "color": CATEGORY_COLOURS.get(category, GREY),
                    "line": {"width": 1, "color": "#FFFFFF"},
                },
            )
        )
    xs = [p[0] for p in pos.values()]
    ys = [p[1] for p in pos.values()]
    x_pad = (max(xs) - min(xs)) * 0.1 or 1
    y_pad = (max(ys) - min(ys)) * 0.06 or 1
    fig.update_layout(
        xaxis={"visible": False, "range": [min(xs) - x_pad, max(xs) + x_pad]},
        yaxis={"visible": False, "range": [min(ys) - y_pad, max(ys) + y_pad]},
    )
    fig = style(fig, 740)
    fig.update_layout(margin={"l": 10, "r": 10, "t": 80, "b": 10})
    return fig


def relationships_page():
    page_header(
        "Product relationships",
        "Products that customers buy together more often "
        "than chance, found with FP-Growth association rule mining.",
    )
    cards(
        [
            ("Association rules", len(res["rules"]), "A → B, one direction each"),
            ("Product pairs", len(pairs), "A + B, both directions combined"),
            (
                "Strongest link",
                f"{pairs['lift'].max():.1f}×",
                "Times more often than chance",
            ),
        ]
    )

    with st.container(border=True):
        st.subheader("Relationship map")
        n_show = st.slider(
            "Strongest pairs shown", 10, min(80, len(pairs)), min(30, len(pairs))
        )
        st.caption(
            "Lines join products bought together. Thicker lines are stronger links; "
            "bigger dots are products bought more often. Hover over any dot to see "
            "its name."
        )
        st.plotly_chart(network_figure(pairs.head(n_show)), key="network")

    with st.container(border=True):
        st.subheader("Hidden opportunities")
        st.caption(
            "Strong links between products from different categories. A "
            "category-only layout would keep these apart."
        )
        st.dataframe(
            readable_pairs(top_non_obvious_pairs(pairs, cat_table, n=10)),
            hide_index=True,
        )

    with st.container(border=True):
        st.subheader("What do customers buy with ...")
        products = sorted(set(pairs["item_a"]) | set(pairs["item_b"]))
        start = products.index("whole milk") if "whole milk" in products else 0
        product = st.selectbox("Product", products, index=start)
        st.dataframe(
            readable_pairs(
                pairs[(pairs["item_a"] == product) | (pairs["item_b"] == product)]
            ),
            hide_index=True,
        )

    with st.expander("All association rules", icon=":material/table_view:"):
        f1, f2 = st.columns(2)
        top_lift = float(round(res["rules"]["lift"].max(), 1))
        min_lift = f1.slider("Minimum lift", 1.0, top_lift, 1.0, 0.1)
        chosen = f2.multiselect(
            "Categories (either product)", sorted(set(cats.values()))
        )
        view = res["rules"][res["rules"]["lift"] >= min_lift].copy()
        if chosen:
            keep = view["antecedent"].map(cats).isin(chosen)
            keep |= view["consequent"].map(cats).isin(chosen)
            view = view[keep]
        st.caption(f"{len(view)} rules")
        st.dataframe(view.round(4), hide_index=True, height=350)
        download(view, "Download rules", "association_rules.csv", "dl_rules")


# ---------- page: store layout ----------


ZONE_TYPES = {"food": "Food", "freezer": "Freezer", "non_food": "Non-food"}
ZONE_COLOURS = {"food": GREEN, "freezer": ICE, "non_food": BLUE}


def zone_card(z, layout, top_n=8):
    """
    One zone: a header with its type, a colour bar showing the category mix, the
    best-selling products as chips, and the full list grouped by category behind a
    'Show all' toggle, so large zones stay tidy.
    """
    kind = "freezer" if z.zid == layout.freezer_zone else (z.group or "food")
    items = sorted(z.items, key=lambda i: -support.get(i, 0))
    counts = Counter(cats[i] for i in items).most_common()
    label = html.escape(counts[0][0].lower()) if counts else "empty"

    mix = "".join(
        f'<span style="flex:{n};background:{CATEGORY_COLOURS.get(cat, GREY)}" '
        f'title="{html.escape(cat)}: {n}"></span>'
        for cat, n in counts
    )
    chips = "".join(
        f'<span class="chip{" staple" if i in layout.staples else ""}">'
        f'<span class="dot" style="background:{CATEGORY_COLOURS.get(cats[i], GREY)}">'
        f"</span>{html.escape(i)}</span>"
        for i in items[:top_n]
    )
    details = ""
    if len(items) > top_n:
        groups = "".join(
            f'<div class="group"><span class="dot" '
            f'style="background:{CATEGORY_COLOURS.get(cat, GREY)}"></span>'
            f"<b>{html.escape(cat)}</b> ({n}): "
            f"{html.escape(', '.join(i for i in items if cats[i] == cat))}</div>"
            for cat, n in counts
        )
        details = (
            f"<details><summary>Show all {len(items)} products by category"
            f"</summary>{groups}</details>"
        )
    return (
        f'<div class="zone {kind}"><div class="zone-head">'
        f'<span class="zone-title">{z.name}</span>'
        f'<span class="badge {kind}">{ZONE_TYPES[kind]}</span></div>'
        f'<div class="meta">{len(items)} products · mostly {label}</div>'
        f'<div class="mix">{mix}</div>{chips}{details}</div>'
    )


def floor_plan_html(layout, config):
    cells = {(z.row, z.col): z for z in layout.zones}
    grid = f"grid-template-columns: repeat({config.cols}, minmax(0, 1fr));"
    parts = [
        '<div class="floor-label">Back of store</div>',
        f'<div class="floor" style="{grid}">',
    ]
    for r in range(config.rows):
        for c in range(config.cols):
            parts.append(zone_card(cells[(r, c)], layout))
    parts.append('</div><div class="entrance">▲ ENTRANCE AND CHECKOUT</div>')
    return "".join(parts)


def floor_legend(layout):
    """Two tidy legend rows: zone types (and best sellers), then product categories."""
    types = "".join(
        f'<span class="item"><span class="swatch" style="background:{ZONE_COLOURS[k]}">'
        f"</span>{name}</span>"
        for k, name in ZONE_TYPES.items()
    )
    if layout.staples:
        types += (
            '<span class="item"><span class="chip staple">best seller</span>'
            "placed at the back</span>"
        )
    categories = "".join(
        f'<span class="item"><span class="dot" style="background:{colour}"></span>'
        f"{html.escape(name)}</span>"
        for name, colour in CATEGORY_COLOURS.items()
    )
    return (
        f'<div class="legend"><span class="heading">Zones</span>{types}</div>'
        f'<div class="legend"><span class="heading">Categories</span>{categories}</div>'
    )


def explanation(item, layout):
    zone = layout.zone_of(item)
    if layout.method.startswith("Category"):
        return (
            "In the category-only layout, products are grouped by category. "
            f"{item.capitalize()} is in {zone.name} with other "
            f"{cats[item].lower()} products."
        )
    return explain_item(item, layout, pairs, cats)


def layout_page():
    page_header(
        "Store layout",
        "Where each product goes on the shop floor. Choose a store "
        "size and a method to compare layouts, or describe your own store.",
    )
    c1, c2 = st.columns([1, 2])
    with c1:
        size = choose(
            "Store size",
            list(STORE_NAMES),
            "small",
            "layout_store",
            lambda k: STORE_NAMES[k],
        )
    with c2:
        method = choose(
            "Method",
            METHOD_ORDER,
            "Rule-based + constraints",
            "layout_method",
            lambda m: SHORT_METHOD[m],
        )

    if size == "custom":
        with st.container(border=True):
            st.markdown("**Describe your store**")
            a, b, c = st.columns(3)
            n_items = a.number_input(
                "Products stocked (best sellers first)",
                20,
                len(support),
                min(100, len(support)),
                10,
            )
            rows = b.number_input("Rows of zones", 2, 6, 3)
            cols = c.number_input("Columns of zones", 2, 8, 4)
        config = StoreConfig(
            "custom", "Custom store", int(n_items), int(rows), int(cols)
        )
        layouts, table = custom_store(
            file_bytes, min_support, min_confidence, int(n_items), int(rows), int(cols)
        )
        layout = layouts[method]
        row = table[table["method"] == method].iloc[0]
    else:
        config = SCENARIOS[size]
        layout = res["layouts"][(size, method)]
        row = metrics[
            (metrics["store"] == config.name) & (metrics["method"] == method)
        ].iloc[0]

    st.caption(
        f"**{config.name}**, {len(layout.item_zone)} products in "
        f"{len(layout.zones)} zones. {METHOD_NOTES[method]}"
    )
    cards(
        [
            (
                "Useful pairs placed close",
                f"{row['useful_pairs_close_pct']}%",
                "Same or neighbouring zone",
            ),
            ("Mixed food / non-food zones", int(row["mixed_zones"]), "0 is best"),
            (
                "Zones with frozen products",
                int(row["frozen_zones"]),
                "1 = one freezer section",
            ),
            (
                "Best sellers' depth",
                f"{row['staple_depth_pct']}%",
                "0% entrance, 100% back",
            ),
        ]
    )

    st.markdown(floor_plan_html(layout, config), unsafe_allow_html=True)
    st.markdown(floor_legend(layout), unsafe_allow_html=True)

    with st.container(border=True):
        st.subheader("Why is this product here?")
        item = st.selectbox("Product", sorted(layout.item_zone), key="explain")
        st.markdown(
            f'<div class="reason">{html.escape(explanation(item, layout))}</div>',
            unsafe_allow_html=True,
        )

    with st.expander("Layout as a table", icon=":material/table_view:"):
        table = layout_table(layout, cat_table)
        st.dataframe(table, hide_index=True, height=320)
        download(table, "Download layout", f"layout_{size}.csv", "dl_layout")


# ---------- page: basket recommender ----------


def recommender_page():
    page_header(
        "Basket recommender",
        "Pick the products in a customer's basket and the "
        "system suggests what they are likely to buy next, using the association "
        "rules. A store can use this for shelf talkers, offers or checkout prompts.",
    )
    summary_t, _, _ = train_test(file_bytes, min_support, min_confidence)
    products = sorted(support.index)
    default = [p for p in ("beef", "onions") if p in products]
    basket = st.multiselect(
        "Products in the basket",
        products,
        default=default,
        placeholder="Choose one or more products",
    )

    left, right = st.columns([3, 2], gap="large")
    with left:
        st.subheader("Suggested next products")
        if not basket:
            st.info("Add at least one product to the basket.")
        else:
            recs = recommend(basket, res["rules"], k=5)
            find_in = res["layouts"][("large", "Rule-based + constraints")]
            if recs.empty:
                st.info(
                    "No strong buying links start from these products. Try adding "
                    "another product."
                )
            for k, r in enumerate(recs.itertuples(), start=1):
                where = ""
                if r.product in find_in.item_zone:
                    where = (
                        f"Found in {find_in.zone_of(r.product).name} of the "
                        "recommended large-store layout."
                    )
                st.markdown(
                    f'<div class="tip"><span class="rank">{k}.</span>'
                    f"<b>{html.escape(r.product)}</b>: {r.confidence:.0%} of customers who "
                    f"buy {html.escape(r.because_of)} also buy it, {r.lift:.1f}× more "
                    f'often than chance.<span class="status">{where}</span></div>',
                    unsafe_allow_html=True,
                )
    with right:
        st.subheader("How well does it work?")
        st.caption(
            "Tested on unseen baskets: one product is hidden from each basket, and "
            "we check whether it appears in the top 5 suggestions. Average of 5 "
            "random splits."
        )
        gain = summary_t["rules_hit_rate_pct"] - summary_t["popularity_hit_rate_pct"]
        cards(
            [
                (
                    "Association rules",
                    f"{summary_t['rules_hit_rate_pct']}%",
                    f"{gain:+.1f} points vs popular products",
                ),
                (
                    "Baseline: most popular products",
                    f"{summary_t['popularity_hit_rate_pct']}%",
                    f"Spread across splits: ± {summary_t['popularity_hit_rate_std']} points",
                ),
            ],
            columns=1,
        )


# ---------- page: model comparison ----------


def comparison_page():
    page_header(
        "Model comparison",
        "Four methods compared for both store sizes. "
        '"Placed close" means two products are in the same or a neighbouring zone.',
    )
    summary_t, test_results, per_split = train_test(
        file_bytes, min_support, min_confidence
    )

    cards(
        [
            ("Random train/test splits", summary_t["splits"], "Results are averaged"),
            (
                "Training / test baskets",
                f"{summary_t['train_baskets']:,} / {summary_t['test_baskets']:,}",
                "80% / 20%",
            ),
            ("Pairs learned", summary_t["pairs_learned"], "Average per split"),
            (
                "Confirmed on test baskets",
                f"{summary_t['rules_confirmed_pct']}%",
                f"± {summary_t['rules_confirmed_std']} points across splits",
            ),
        ]
    )
    method_legend()

    with st.container(border=True):
        st.plotly_chart(
            method_chart(
                test_results,
                "test_useful_pairs_close_pct",
                "New customers: useful pairs placed close (mean of 5 splits)",
                "Pairs placed close",
                error="test_useful_pairs_close_std",
            ),
            key="cmp_test",
        )
        st.caption("Error bars show the standard deviation across the 5 random splits.")

    left, right = st.columns(2)
    with left, st.container(border=True):
        st.plotly_chart(
            method_chart(
                metrics,
                "mixed_zones",
                "Zones mixing food and non-food",
                "Zones",
                percent=False,
            ),
            key="cmp_mixed",
        )
    with right, st.container(border=True):
        st.plotly_chart(
            method_chart(
                metrics,
                "frozen_zones",
                "Zones holding frozen products",
                "Zones",
                percent=False,
            ),
            key="cmp_frozen",
        )

    left, right = st.columns(2)
    with left, st.container(border=True):
        st.plotly_chart(
            method_chart(
                metrics,
                "staple_depth_pct",
                "Best sellers' depth into store",
                "Depth into store",
            ),
            key="cmp_depth",
        )
    with right, st.container(border=True):
        usable = metrics.drop_duplicates("store").melt(
            id_vars="store",
            value_vars=["useful_pct", "redundant_pct", "incompatible_pct"],
            var_name="type",
            value_name="pct",
        )
        usable["type"] = usable["type"].map(
            {
                "useful_pct": "Useful",
                "redundant_pct": "Redundant (same category)",
                "incompatible_pct": "Impractical (food + non-food)",
            }
        )
        usable["store"] = usable["store"].map(lambda s: SHORT_STORE.get(s, s))
        fig = px.bar(
            usable,
            x="pct",
            y="store",
            color="type",
            text="pct",
            orientation="h",
            color_discrete_sequence=[GREEN, SAND, ROSE],
            title="How many statistical pairs are usable on their own?",
            labels={"store": "", "pct": "Share of pairs", "type": ""},
        )
        fig.update_traces(
            texttemplate="%{text:.0f}%",
            textposition="inside",
            insidetextanchor="middle",
            textfont_color="#FFFFFF",
            hovertemplate="%{y}<br>%{x:.1f}%<extra></extra>",
        )
        fig.update_traces(
            textfont_color=INK, selector={"name": "Redundant (same category)"}
        )
        fig = style(fig, 400)
        fig.update_xaxes(
            range=[0, 100], ticksuffix="%", showgrid=True, gridcolor="#E9EDEB"
        )
        fig.update_yaxes(showgrid=False)
        st.plotly_chart(fig, key="cmp_usable")

    with st.container(border=True):
        st.subheader("Apriori vs FP-Growth")
        st.caption(
            "Both algorithms find frequent itemsets. They are run on the same baskets "
            "at several support thresholds and timed (fastest of 3 runs)."
        )
        timing = algorithm_timing(file_bytes)
        long = timing.melt(
            id_vars="min_support",
            value_vars=["apriori_seconds", "fpgrowth_seconds"],
            var_name="algorithm",
            value_name="seconds",
        )
        long["algorithm"] = long["algorithm"].map(
            {"apriori_seconds": "Apriori", "fpgrowth_seconds": "FP-Growth"}
        )
        fig = px.line(
            long,
            x="min_support",
            y="seconds",
            color="algorithm",
            markers=True,
            color_discrete_map={"Apriori": SAND, "FP-Growth": GREEN},
            labels={
                "min_support": "Minimum support (lower = more itemsets)",
                "seconds": "Run time (seconds)",
                "algorithm": "",
            },
        )
        fig.update_traces(
            line_width=3,
            marker_size=9,
            hovertemplate="%{y:.3f} s<extra>%{fullData.name}</extra>",
        )
        fig = style(fig, 400)
        fig.update_xaxes(
            autorange="reversed", tickformat=".2%", showgrid=True, gridcolor="#E9EDEB"
        )
        fig.update_yaxes(type="log", title="Run time in seconds (log scale)")
        st.plotly_chart(fig, key="cmp_algorithms")
        same = (
            "found exactly the same itemsets"
            if timing["same_results"].all()
            else ("did not always find the same itemsets")
        )
        st.caption(f"At every threshold, the two algorithms {same}.")
        st.dataframe(
            timing.rename(
                columns={
                    "min_support": "Minimum support",
                    "itemsets_found": "Itemsets found",
                    "apriori_seconds": "Apriori (s)",
                    "fpgrowth_seconds": "FP-Growth (s)",
                    "fpgrowth_speedup": "FP-Growth speed-up (×)",
                    "same_results": "Same results",
                }
            ),
            hide_index=True,
        )

    names = {
        "store": "Store",
        "method": "Method",
        "products": "Products",
        "zones": "Zones",
        "pairs": "Pairs",
        "useful_pairs_close_pct": "Useful pairs close (%)",
        "all_pairs_close_pct": "All pairs close (%)",
        "strength_weighted_close_pct": "Strength-weighted close (%)",
        "cross_category_top20_pct": "Top-20 pairs crossing categories (%)",
        "useful_pct": "Useful pairs (%)",
        "redundant_pct": "Redundant pairs (%)",
        "incompatible_pct": "Impractical pairs (%)",
        "mixed_zones": "Mixed zones",
        "frozen_zones": "Frozen zones",
        "staple_depth_pct": "Best sellers' depth (%)",
        "forced_placements": "Forced placements",
    }
    with st.expander("Full results on all data", icon=":material/table_view:"):
        st.dataframe(metrics.rename(columns=names), hide_index=True)
        download(metrics, "Download results", "evaluation_metrics.csv", "dl_metrics")
    with st.expander("Full train/test results", icon=":material/table_view:"):
        st.dataframe(
            test_results.rename(
                columns={
                    "store": "Store",
                    "method": "Method",
                    "test_pairs_close_pct": "All test pairs close (%)",
                    "test_pairs_close_std": "All pairs spread (std)",
                    "test_useful_pairs_close_pct": "Useful test pairs close (%)",
                    "test_useful_pairs_close_std": "Useful pairs spread (std)",
                }
            ),
            hide_index=True,
        )
        download(
            test_results,
            "Download train/test results",
            "train_test_results.csv",
            "dl_test",
        )
        st.caption("Every individual split:")
        st.dataframe(per_split, hide_index=True, height=260)
    with st.expander("What the practical rules changed", icon=":material/rule:"):
        st.dataframe(
            res["comparisons"].rename(
                columns={
                    "store": "Store",
                    "pairs_compared": "Pairs compared",
                    "same_zone_agreement_pct": "Same-zone decisions that agree (%)",
                    "pairs_split": "Pairs split apart by the rules",
                }
            ),
            hide_index=True,
        )


# ---------- page: recommendations ----------


def recommendation_rows(layout, n=10):
    """The strongest cross-category pairs this store stocks, as placement suggestions."""
    placed = layout.item_zone
    stocked = pairs[pairs["item_a"].isin(placed) & pairs["item_b"].isin(placed)]
    rows = []
    for p in top_non_obvious_pairs(stocked, cat_table, n=n).itertuples():
        conf_ab = p.conf_a_to_b if pd.notna(p.conf_a_to_b) else 0
        conf_ba = p.conf_b_to_a if pd.notna(p.conf_b_to_a) else 0
        if conf_ab >= conf_ba:
            a, b, conf = p.item_a, p.item_b, conf_ab
        else:
            a, b, conf = p.item_b, p.item_a, conf_ba
        gap = zone_gap(layout.zone_of(a), layout.zone_of(b))
        status = (
            "Already close in the recommended layout"
            if gap <= 1
            else ("Far apart in the recommended layout: worth moving closer")
        )
        rows.append(
            {
                "buy": a,
                "also_buy": b,
                "confidence": round(conf, 3),
                "lift": round(p.lift, 2),
                "status": status,
            }
        )
    return rows


def recommendations_page():
    page_header(
        "Recommendations",
        "Practical placement suggestions for the store owner, "
        "based on the strongest buying links.",
    )
    store_key = choose(
        "Store size", list(SCENARIOS), "small", "rec_store", lambda k: STORE_NAMES[k]
    )
    layout = res["layouts"][(store_key, "Rule-based + constraints")]
    rows = recommendation_rows(layout)

    left, right = st.columns([3, 2], gap="large")
    with left:
        st.subheader("Top 10 placement suggestions")
        for k, r in enumerate(rows, start=1):
            st.markdown(
                f'<div class="tip"><span class="rank">{k}.</span>'
                f"<b>Place {html.escape(r['also_buy'])} near {html.escape(r['buy'])}.</b> "
                f"{r['confidence']:.0%} of customers who buy {html.escape(r['buy'])} also buy "
                f"{html.escape(r['also_buy'])}, {r['lift']:.1f}× more often than chance."
                f'<span class="status">{r["status"]}</span></div>',
                unsafe_allow_html=True,
            )
        download(
            pd.DataFrame(rows), "Download suggestions", "suggestions.csv", "dl_tips"
        )
    with right:
        st.subheader("General advice")
        best = [
            i
            for i in support.index
            if cats[i]
            not in ("Household & cleaning", "Personal care", "Other non-food", "Frozen")
        ][:3]
        advice = [
            (
                f"Put the best sellers, <b>{', '.join(best)}</b>, at the back of the store "
                "so customers walk past other products to reach them."
            ),
            (
                "Keep food and non-food products in separate zones, even when the data "
                "links them."
            ),
            (
                "Keep all frozen products in one freezer section near the checkout, so they "
                "stay cold until the customer pays."
            ),
            (
                "A small mart can keep its category layout and add the top suggestions. A "
                "large store benefits from the full recommended layout."
            ),
            (
                "Re-run the analysis every few months with new sales data, because buying "
                "habits change with seasons."
            ),
        ]
        for text in advice:
            st.markdown(f'<div class="tip">{text}</div>', unsafe_allow_html=True)

    with st.container(border=True):
        st.subheader("Missed sales opportunities")
        st.caption(
            "For the strongest cross-category pairs: how many baskets contained only "
            "one of the two products. These customers might have bought both if the "
            "products were placed together. The data has no prices, so this counts "
            "baskets, not money."
        )
        table = missed(file_bytes, min_support, min_confidence)
        top = table.head(10).iloc[::-1].copy()
        top["pair"] = top["item_a"] + " + " + top["item_b"]
        long = top.melt(
            id_vars="pair",
            value_vars=["baskets_with_both", "missed_baskets"],
            var_name="type",
            value_name="baskets",
        )
        long["type"] = long["type"].map(
            {
                "baskets_with_both": "Bought both",
                "missed_baskets": "Bought only one of the two",
            }
        )
        fig = px.bar(
            long,
            x="baskets",
            y="pair",
            color="type",
            orientation="h",
            text="baskets",
            color_discrete_map={
                "Bought both": GREEN,
                "Bought only one of the two": SAND,
            },
            labels={"baskets": "Baskets", "pair": "", "type": ""},
        )
        fig.update_traces(
            textposition="inside",
            insidetextanchor="middle",
            textfont_color="#FFFFFF",
            hovertemplate="%{y}<br>%{x:,} baskets<extra></extra>",
        )
        fig.update_traces(
            textfont_color=INK, selector={"name": "Bought only one of the two"}
        )
        fig = style(fig, 480)
        fig.update_xaxes(showgrid=True, gridcolor="#E9EDEB")
        fig.update_yaxes(showgrid=False)
        st.plotly_chart(fig, key="missed")
        st.dataframe(
            table.rename(
                columns={
                    "item_a": "Product A",
                    "item_b": "Product B",
                    "lift": "Lift",
                    "baskets_with_both": "Bought both",
                    "a_without_b": "A without B",
                    "b_without_a": "B without A",
                    "missed_baskets": "Missed baskets",
                }
            ),
            hide_index=True,
        )
        download(
            table,
            "Download missed opportunities",
            "missed_opportunities.csv",
            "dl_missed",
        )


# ---------- navigation ----------

pages = [
    st.Page(overview_page, title="Overview", icon=":material/home:", default=True),
    st.Page(data_page, title="Data", icon=":material/database:"),
    st.Page(relationships_page, title="Product relationships", icon=":material/hub:"),
    st.Page(layout_page, title="Store layout", icon=":material/grid_view:"),
    st.Page(
        recommender_page, title="Basket recommender", icon=":material/shopping_cart:"
    ),
    st.Page(comparison_page, title="Model comparison", icon=":material/bar_chart:"),
    st.Page(recommendations_page, title="Recommendations", icon=":material/lightbulb:"),
]
st.navigation(pages).run()
