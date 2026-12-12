"""
Runs the whole project once and saves every table and chart for the report.

Usage:
    python run_analysis.py

Everything is saved in the outputs/ folder:
    tables/   CSV files (rules, pairs, layouts, evaluation results)
    figures/  PNG charts for the report
"""

import json
import re
from pathlib import Path

import pandas as pd

from src import charts
from src.categories import build_category_table
from src.data import basket_sizes, dataset_summary, item_support, load_transactions
from src.evaluation import (
    layout_table,
    missed_opportunities,
    run_all_scenarios,
    run_train_test,
    top_non_obvious_pairs,
)
from src.mining import (
    compare_algorithms,
    mine_rules,
    rules_to_pairs,
    threshold_sensitivity,
)
from src.placement import SCENARIOS

DATA_PATH = "data/groceries.csv"
MIN_SUPPORT = 0.005
MIN_CONFIDENCE = 0.1

OUT = Path("outputs")
TABLES = OUT / "tables"
FIGURES = OUT / "figures"


def save_table(df, name):
    df.to_csv(TABLES / name, index=False)


def main():
    TABLES.mkdir(parents=True, exist_ok=True)
    FIGURES.mkdir(parents=True, exist_ok=True)
    charts.apply_style()

    print("1/8 Loading data ...")
    transactions = load_transactions(DATA_PATH)
    support = item_support(transactions)
    categories = build_category_table(support.index)
    summary = dataset_summary(transactions)
    save_table(categories, "item_categories.csv")
    save_table(support.rename_axis("item").reset_index(), "item_support.csv")

    charts.ranked_bars(
        support.head(20) * 100, "The 20 most frequently bought products",
        f"Share of all {len(transactions):,} baskets that contain each product",
        "Share of baskets",
        FIGURES / "fig01_top_products.png", percent=True,
    )
    charts.basket_size_chart(basket_sizes(transactions), FIGURES / "fig02_basket_sizes.png")
    counts = categories["category"].value_counts()
    charts.ranked_bars(
        counts, "Products per category", "Categories are used by the placement rules",
        "Number of products", FIGURES / "fig03_categories.png",
        colours=[charts.CATEGORY_COLOURS[c] for c in counts.index[::-1]],
    )

    print("2/8 Testing thresholds ...")
    sensitivity = threshold_sensitivity(transactions)
    save_table(sensitivity, "threshold_sensitivity.csv")
    charts.threshold_chart(sensitivity, MIN_SUPPORT, FIGURES / "fig04_threshold_sensitivity.png")

    print("3/8 Comparing Apriori and FP-Growth (this takes a little while) ...")
    algorithms = compare_algorithms(transactions)
    save_table(algorithms, "algorithm_comparison.csv")
    charts.algorithm_chart(algorithms, FIGURES / "fig05_algorithm_comparison.png")

    print("4/8 Mining association rules ...")
    rules = mine_rules(transactions, MIN_SUPPORT, MIN_CONFIDENCE)
    pairs = rules_to_pairs(rules)
    save_table(rules, "association_rules.csv")
    save_table(pairs, "product_pairs.csv")
    save_table(top_non_obvious_pairs(pairs, categories), "top_non_obvious_pairs.csv")

    print("5/8 Building and evaluating layouts ...")
    layouts, metrics, comparisons = run_all_scenarios(support, pairs, categories, SCENARIOS)
    save_table(metrics, "evaluation_metrics.csv")
    save_table(comparisons, "constraint_impact.csv")
    for (store, method), layout in layouts.items():
        slug = re.sub(r"[^a-z]+", "_", method.lower()).strip("_")
        save_table(layout_table(layout, categories), f"layout_{store}_{slug}.csv")

    charts.method_chart(
        metrics, "useful_pairs_close_pct", "Useful pairs placed close together",
        "Share of cross-category pairs in the same or a neighbouring zone (all data)",
        "Pairs placed close", FIGURES / "fig06_useful_pairs_close.png",
    )
    charts.method_chart(
        metrics, "mixed_zones", "Zones mixing food and non-food",
        "Lower is better: a real store keeps these apart", "Zones",
        FIGURES / "fig07_mixed_zones.png", percent=False,
    )
    charts.method_chart(
        metrics, "frozen_zones", "Zones holding frozen products",
        "1 means every frozen product sits in a single freezer section", "Zones",
        FIGURES / "fig08_frozen_zones.png", percent=False,
    )
    charts.method_chart(
        metrics, "staple_depth_pct", "How far back the best sellers are placed",
        "0% = at the entrance, 100% = the zone furthest away", "Depth into the store",
        FIGURES / "fig09_staple_depth.png",
    )
    charts.usefulness_chart(metrics, FIGURES / "fig10_pair_usefulness.png")

    print("6/8 Train/test evaluation over 5 random splits ...")
    split_summary, test_results, per_split = run_train_test(
        transactions, categories, SCENARIOS, MIN_SUPPORT, MIN_CONFIDENCE
    )
    save_table(test_results, "train_test_results.csv")
    save_table(per_split, "train_test_per_split.csv")
    charts.method_chart(
        test_results, "test_useful_pairs_close_pct",
        "New customers: useful pairs placed close together",
        "Unseen test baskets, mean of 5 random splits; error bars show the spread",
        "Pairs placed close", FIGURES / "fig11_test_useful_pairs_close.png",
        error="test_useful_pairs_close_std",
    )
    charts.recommender_chart(split_summary, FIGURES / "fig12_recommender_hit_rate.png")

    print("7/8 Finding missed sales opportunities ...")
    missed = missed_opportunities(transactions, pairs, categories)
    save_table(missed, "missed_opportunities.csv")
    charts.missed_chart(missed, FIGURES / "fig13_missed_opportunities.png")

    print("8/8 Saving summary ...")
    report = {
        "dataset": summary,
        "thresholds": {"min_support": MIN_SUPPORT, "min_confidence": MIN_CONFIDENCE},
        "rules": len(rules),
        "product_pairs": len(pairs),
        "train_test": split_summary,
    }
    (OUT / "summary.json").write_text(json.dumps(report, indent=2))

    pd.set_option("display.width", 200)
    print("\nDATASET:", summary)
    print(f"RULES: {len(rules)} rules -> {len(pairs)} product pairs")
    print("\nAPRIORI vs FP-GROWTH")
    print(algorithms.to_string(index=False))
    print("\nFULL DATA RESULTS")
    print(metrics[["store", "method", "useful_pairs_close_pct", "mixed_zones",
                   "frozen_zones", "staple_depth_pct"]].to_string(index=False))
    print("\nTRAIN/TEST (5 splits):", split_summary)
    print(test_results.to_string(index=False))
    print("\nMISSED OPPORTUNITIES (top 5)")
    print(missed.head(5).to_string(index=False))
    print(f"\nDone. Tables in {TABLES}/ and charts in {FIGURES}/")


if __name__ == "__main__":
    main()