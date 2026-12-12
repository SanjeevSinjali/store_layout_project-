"""
Stage 1: association rule mining.

FP-Growth finds the products that are bought together often (frequent itemsets),
and association rules turn them into "customers who buy A also buy B" rules.
compare_algorithms() checks FP-Growth against the older Apriori algorithm.
"""

import time

import pandas as pd
from mlxtend.frequent_patterns import apriori, association_rules, fpgrowth
from mlxtend.preprocessing import TransactionEncoder

RULE_COLUMNS = ["antecedent", "consequent", "antecedent_support", "consequent_support",
                "support", "confidence", "lift"]


def one_hot(transactions):
    """Turn baskets into a True/False table: one row per basket, one column per product."""
    encoder = TransactionEncoder()
    array = encoder.fit(transactions).transform(transactions)
    return pd.DataFrame(array, columns=encoder.columns_)


def mine_rules(transactions, min_support=0.005, min_confidence=0.1, min_lift=1.0):
    """Find single-product rules (A -> B) that pass all three thresholds, strongest first."""
    basket_table = one_hot(transactions)
    itemsets = fpgrowth(basket_table, min_support=min_support, use_colnames=True, max_len=2)
    if itemsets.empty or itemsets["itemsets"].map(len).max() < 2:
        return pd.DataFrame(columns=RULE_COLUMNS)

    rules = association_rules(itemsets, num_itemsets=len(basket_table),
                              metric="confidence", min_threshold=min_confidence)
    rules = rules.rename(columns={"antecedent support": "antecedent_support",
                                  "consequent support": "consequent_support"})
    rules["antecedent"] = rules["antecedents"].map(lambda s: next(iter(s)))
    rules["consequent"] = rules["consequents"].map(lambda s: next(iter(s)))
    rules = rules[RULE_COLUMNS]
    rules = rules[rules["lift"] > min_lift]
    return rules.sort_values(["lift", "confidence"], ascending=False).reset_index(drop=True)


def rules_to_pairs(rules):
    """
    Combine A -> B and B -> A into one row per product pair.
    Lift is the same both ways; confidence is kept for each direction.
    """
    columns = ["item_a", "item_b", "support", "lift", "conf_a_to_b", "conf_b_to_a"]
    if rules.empty:
        return pd.DataFrame(columns=columns)

    confidence = {(r.antecedent, r.consequent): r.confidence for r in rules.itertuples()}
    seen, rows = set(), []
    for r in rules.itertuples():
        a, b = sorted((r.antecedent, r.consequent))
        if (a, b) in seen:
            continue
        seen.add((a, b))
        rows.append({"item_a": a, "item_b": b, "support": r.support, "lift": r.lift,
                     "conf_a_to_b": confidence.get((a, b)),
                     "conf_b_to_a": confidence.get((b, a))})
    pairs = pd.DataFrame(rows, columns=columns)
    return pairs.sort_values("lift", ascending=False).reset_index(drop=True)


def threshold_sensitivity(transactions, supports=(0.02, 0.01, 0.0075, 0.005, 0.0025),
                          confidences=(0.1, 0.2, 0.3)):
    """How many rules survive at different thresholds (for the methodology chapter)."""
    rows = []
    for s in supports:
        for c in confidences:
            rules = mine_rules(transactions, min_support=s, min_confidence=c)
            rows.append({"min_support": s, "min_confidence": c, "rules": len(rules),
                         "product_pairs": len(rules_to_pairs(rules))})
    return pd.DataFrame(rows)


def compare_algorithms(transactions, supports=(0.02, 0.01, 0.0075, 0.005, 0.0025), repeats=3):
    """
    Run Apriori and FP-Growth on the same baskets at several support thresholds.
    Records the fastest of `repeats` runs for each, and checks they find the same itemsets.
    """
    basket_table = one_hot(transactions)
    rows = []
    for s in supports:
        seconds, found = {}, {}
        for name, algorithm in (("apriori", apriori), ("fpgrowth", fpgrowth)):
            best = float("inf")
            for _ in range(repeats):
                start = time.perf_counter()
                itemsets = algorithm(basket_table, min_support=s, use_colnames=True)
                best = min(best, time.perf_counter() - start)
            seconds[name] = best
            found[name] = set(itemsets["itemsets"])
        rows.append({
            "min_support": s,
            "itemsets_found": len(found["fpgrowth"]),
            "apriori_seconds": round(seconds["apriori"], 4),
            "fpgrowth_seconds": round(seconds["fpgrowth"], 4),
            "fpgrowth_speedup": round(seconds["apriori"] / max(seconds["fpgrowth"], 1e-9), 2),
            "same_results": found["apriori"] == found["fpgrowth"],
        })
    return pd.DataFrame(rows)