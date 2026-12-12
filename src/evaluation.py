"""
Stage 3: evaluating the layouts.

Four layouts are built for every store size:
  - Category-based (baseline)  how many stores arrange products today, no data used
  - ML clustering              spectral clustering on the purchase links
  - Rule-based                 greedy placement, association strength only
  - Rule-based + constraints   greedy placement with C1 to C4

Two kinds of evaluation:

1. On the full data (describes the layouts)
   - useful_pairs_close_pct: share of useful pairs placed in the same or next zone (H1)
   - cross_category_top20_pct: share of the 20 strongest pairs crossing categories (H1)
   - useful_pct / redundant_pct / incompatible_pct: how many pairs are usable (H2)
   - mixed_zones: zones mixing food and non-food (H2)
   - frozen_zones: zones holding frozen products (1 = a single freezer section)
   - staple_depth_pct: how far back the best sellers are (0% entrance, 100% back)

2. Repeated train/test splits (does the layout work for future customers?)
   For each of 5 random splits, patterns are learned from 80% of baskets, layouts are
   built from them, and then tested on the other 20%, which the model has never seen.
   Results are averaged over the 5 splits, with the standard deviation as the spread.
   - rules_confirmed_pct: share of learned pairs that still have lift > 1 in test data
   - test_useful_pairs_close_pct: share of useful pairs bought together by test
     customers that the layout placed in the same or next zone
   - recommender hit rate: share of hidden products the basket recommender suggests
"""

import random
from itertools import combinations

import pandas as pd

from .baseline import build_category_layout
from .clustering import build_cluster_layout
from .data import item_support
from .mining import mine_rules, rules_to_pairs
from .placement import build_layout, classify_pair, zone_gap
from .recommender import hit_rate

METHOD_ORDER = [
    "Category-based (baseline)",
    "ML clustering",
    "Rule-based",
    "Rule-based + constraints",
]
SPLIT_SEEDS = (42, 7, 123, 2024, 99)


def _pct(value):
    """Turn a share (0 to 1) into a rounded percentage."""
    return round(float(value) * 100, 1) if pd.notna(value) else 0.0


def _lookup(category_table):
    categories = dict(zip(category_table["item"], category_table["category"]))
    groups = dict(zip(category_table["item"], category_table["group"]))
    return categories, groups


def build_all_layouts(support, pairs, category_table, config):
    """The four layouts for one store size, in METHOD_ORDER."""
    return [
        build_category_layout(support, pairs, category_table, config),
        build_cluster_layout(support, pairs, category_table, config),
        build_layout(support, pairs, category_table, config, constrained=False),
        build_layout(support, pairs, category_table, config, constrained=True),
    ]


# ---------- evaluation on the full data ----------


def pairs_with_gaps(layout, pairs):
    """Pairs the store carries, with the number of steps between their two zones."""
    placed = layout.item_zone
    p = pairs[pairs["item_a"].isin(placed) & pairs["item_b"].isin(placed)].copy()
    p["gap"] = [
        zone_gap(layout.zone_of(a), layout.zone_of(b))
        for a, b in zip(p["item_a"], p["item_b"])
    ]
    return p


def staple_depth(layout, support, category_table, n=3):
    """Average depth of the top food sellers: 0% = entrance, 100% = furthest zone."""
    categories, groups = _lookup(category_table)
    top = [
        i for i in support.index
        if i in layout.item_zone and groups[i] == "food" and categories[i] != "Frozen"
    ][:n]
    deepest = max(z.distance for z in layout.zones) or 1
    if not top:
        return 0.0
    return _pct(sum(layout.zone_of(i).distance for i in top) / len(top) / deepest)


def evaluate_layout(layout, pairs, support, category_table):
    categories, groups = _lookup(category_table)
    p = pairs_with_gaps(layout, pairs)
    p["status"] = [
        classify_pair(a, b, categories, groups)
        for a, b in zip(p["item_a"], p["item_b"])
    ]
    close = p["gap"] <= 1
    useful = p[p["status"] == "useful"]
    top20 = p.nlargest(20, "lift")
    n = max(len(p), 1)
    mixed = sum(1 for z in layout.zones if len({groups[i] for i in z.items}) > 1)
    frozen = sum(1 for z in layout.zones if any(categories[i] == "Frozen" for i in z.items))

    return {
        "store": layout.config.name,
        "method": layout.method,
        "products": len(layout.item_zone),
        "zones": len(layout.zones),
        "pairs": len(p),
        "all_pairs_close_pct": _pct(close.mean()) if len(p) else 0.0,
        "strength_weighted_close_pct": (
            _pct((p["lift"] * close).sum() / p["lift"].sum()) if len(p) else 0.0
        ),
        "useful_pairs_close_pct": _pct((useful["gap"] <= 1).mean()) if len(useful) else 0.0,
        "cross_category_top20_pct": (
            _pct((top20["status"] != "redundant").mean()) if len(top20) else 0.0
        ),
        "useful_pct": _pct((p["status"] == "useful").sum() / n),
        "redundant_pct": _pct((p["status"] == "redundant").sum() / n),
        "incompatible_pct": _pct((p["status"] == "incompatible").sum() / n),
        "mixed_zones": mixed,
        "frozen_zones": frozen,
        "staple_depth_pct": staple_depth(layout, support, category_table),
        "forced_placements": len(layout.forced_placements),
    }


def compare_layouts(unconstrained, constrained, pairs):
    """How differently the two rule-based modes treat the same pairs."""
    gap_u = pairs_with_gaps(unconstrained, pairs).set_index(["item_a", "item_b"])["gap"]
    gap_c = pairs_with_gaps(constrained, pairs).set_index(["item_a", "item_b"])["gap"]
    both = pd.concat([gap_u.rename("u"), gap_c.rename("c")], axis=1).dropna()
    if both.empty:
        return {"pairs_compared": 0, "same_zone_agreement_pct": 0.0, "pairs_split": 0}
    agree = ((both["u"] == 0) == (both["c"] == 0)).mean()
    split = ((both["u"] == 0) & (both["c"] > 1)).sum()
    return {
        "pairs_compared": len(both),
        "same_zone_agreement_pct": _pct(agree),
        "pairs_split": int(split),
    }


def evaluate_store(support, pairs, category_table, config):
    """Build the four layouts for one store and evaluate each. Returns (layouts, table)."""
    layouts = {
        layout.method: layout
        for layout in build_all_layouts(support, pairs, category_table, config)
    }
    table = pd.DataFrame(
        [evaluate_layout(lay, pairs, support, category_table) for lay in layouts.values()]
    )
    return layouts, table


def run_all_scenarios(support, pairs, category_table, scenarios):
    """Build and evaluate every layout for every store size."""
    layouts, tables, comparisons = {}, [], []
    for key, config in scenarios.items():
        store_layouts, table = evaluate_store(support, pairs, category_table, config)
        for method, layout in store_layouts.items():
            layouts[(key, method)] = layout
        tables.append(table)
        comparison = compare_layouts(
            store_layouts["Rule-based"], store_layouts["Rule-based + constraints"], pairs
        )
        comparisons.append({"store": config.name, **comparison})
    return layouts, pd.concat(tables, ignore_index=True), pd.DataFrame(comparisons)


# ---------- repeated train / test evaluation ----------


def train_test_split(transactions, test_share=0.2, seed=42):
    """Shuffle the baskets (with a fixed seed) and split them into train and test."""
    shuffled = transactions[:]
    random.Random(seed).shuffle(shuffled)
    cut = int(len(shuffled) * (1 - test_share))
    return shuffled[:cut], shuffled[cut:]


def basket_pair_counts(transactions):
    """How many baskets contain each product pair."""
    counts = {}
    for basket in transactions:
        for a, b in combinations(sorted(basket), 2):
            counts[(a, b)] = counts.get((a, b), 0) + 1
    return counts


def rules_confirmed(train_pairs, test_transactions):
    """Share of pairs learned from training data that still have lift > 1 in test data."""
    n = len(test_transactions)
    support = item_support(test_transactions)
    counts = basket_pair_counts(test_transactions)
    confirmed = 0
    for p in train_pairs.itertuples():
        together = counts.get((p.item_a, p.item_b), 0) / n
        expected = support.get(p.item_a, 0) * support.get(p.item_b, 0)
        if expected > 0 and together / expected > 1:
            confirmed += 1
    return _pct(confirmed / max(len(train_pairs), 1))


def evaluate_on_test(layout, test_counts, category_table):
    """How often products bought together by unseen customers are placed close."""
    categories, groups = _lookup(category_table)
    placed = layout.item_zone
    total = close = useful_total = useful_close = 0
    for (a, b), count in test_counts.items():
        if a not in placed or b not in placed:
            continue
        is_close = zone_gap(layout.zone_of(a), layout.zone_of(b)) <= 1
        total += count
        close += count * is_close
        if classify_pair(a, b, categories, groups) == "useful":
            useful_total += count
            useful_close += count * is_close
    return {
        "test_pairs_close_pct": _pct(close / total) if total else 0.0,
        "test_useful_pairs_close_pct": _pct(useful_close / useful_total) if useful_total else 0.0,
    }


def one_split(transactions, category_table, scenarios, min_support, min_confidence, seed):
    """Train on 80%, test on 20%, for one random split."""
    train, test = train_test_split(transactions, seed=seed)
    train_support = item_support(train)
    train_rules = mine_rules(train, min_support, min_confidence)
    train_pairs = rules_to_pairs(train_rules)
    test_counts = basket_pair_counts(test)

    summary = {
        "seed": seed,
        "train_baskets": len(train),
        "test_baskets": len(test),
        "pairs_learned": len(train_pairs),
        "rules_confirmed_pct": rules_confirmed(train_pairs, test),
        **hit_rate(test, train_rules, train_support, k=5, seed=seed),
    }
    rows = []
    for config in scenarios.values():
        for layout in build_all_layouts(train_support, train_pairs, category_table, config):
            rows.append({
                "seed": seed,
                "store": config.name,
                "method": layout.method,
                **evaluate_on_test(layout, test_counts, category_table),
            })
    return summary, rows


def run_train_test(transactions, category_table, scenarios, min_support, min_confidence,
                   seeds=SPLIT_SEEDS):
    """
    Repeat the train/test evaluation for several random splits.
    Returns (summary, results, per_split):
      summary    averages and spreads over the splits (one dictionary)
      results    one row per store and method, with mean and standard deviation
      per_split  every individual result, for the report appendix
    """
    summaries, rows = [], []
    for seed in seeds:
        summary, split_rows = one_split(
            transactions, category_table, scenarios, min_support, min_confidence, seed
        )
        summaries.append(summary)
        rows += split_rows

    splits = pd.DataFrame(summaries)
    per_split = pd.DataFrame(rows)
    summary = {
        "splits": len(seeds),
        "train_baskets": int(splits["train_baskets"].iloc[0]),
        "test_baskets": int(splits["test_baskets"].iloc[0]),
        "pairs_learned": round(float(splits["pairs_learned"].mean()), 1),
    }
    for column in ("rules_confirmed_pct", "rules_hit_rate_pct", "popularity_hit_rate_pct"):
        summary[column] = round(float(splits[column].mean()), 1)
        summary[column.replace("_pct", "_std")] = round(float(splits[column].std()), 1)

    results = (
        per_split.groupby(["store", "method"], sort=False)
        .agg(
            test_pairs_close_pct=("test_pairs_close_pct", "mean"),
            test_pairs_close_std=("test_pairs_close_pct", "std"),
            test_useful_pairs_close_pct=("test_useful_pairs_close_pct", "mean"),
            test_useful_pairs_close_std=("test_useful_pairs_close_pct", "std"),
        )
        .round(1)
        .reset_index()
    )
    return summary, results, per_split


# ---------- tables for the report and dashboard ----------


def top_non_obvious_pairs(pairs, category_table, n=15):
    """Strongest useful pairs: different categories, same group (food or non-food)."""
    categories, groups = _lookup(category_table)
    mask = [
        classify_pair(a, b, categories, groups) == "useful"
        for a, b in zip(pairs["item_a"], pairs["item_b"])
    ]
    out = pairs[mask].head(n).copy()
    out["category_a"] = out["item_a"].map(categories)
    out["category_b"] = out["item_b"].map(categories)
    return out


def missed_opportunities(transactions, pairs, category_table, n=15):
    """
    For the strongest useful pairs, count the baskets that had one product but not the
    other: customers who might have bought both if the products were placed together.
    """
    baskets = [set(b) for b in transactions]
    rows = []
    for p in top_non_obvious_pairs(pairs, category_table, n).itertuples():
        with_a = sum(1 for b in baskets if p.item_a in b)
        with_b = sum(1 for b in baskets if p.item_b in b)
        both = sum(1 for b in baskets if p.item_a in b and p.item_b in b)
        rows.append({
            "item_a": p.item_a,
            "item_b": p.item_b,
            "lift": round(p.lift, 2),
            "baskets_with_both": both,
            "a_without_b": with_a - both,
            "b_without_a": with_b - both,
            "missed_baskets": with_a + with_b - 2 * both,
        })
    return pd.DataFrame(rows)


def layout_table(layout, category_table):
    """One row per product with its zone, for saving to CSV."""
    categories, _ = _lookup(category_table)
    rows = [
        {
            "zone": z.name,
            "distance_from_entrance": z.distance,
            "zone_type": "freezer" if z.zid == layout.freezer_zone else z.group,
            "item": item,
            "category": categories[item],
            "staple": item in layout.staples,
        }
        for z in layout.zones
        for item in z.items
    ]
    return pd.DataFrame(rows)