"""
Basket recommender: "customers with these products in their basket also buy ...".

It uses the association rules from Stage 1. For every product in the basket, it looks
up the rules that start with that product, and suggests the products those rules
point to, strongest (highest confidence) first.

It is evaluated with a hit-rate test on unseen baskets: one product is hidden from
each test basket, and we check whether the recommender suggests it among its top k.
"""

import random

import pandas as pd


def rules_by_product(rules):
    """Group the rules by their first product, for fast lookups."""
    lookup = {}
    for r in rules.itertuples():
        lookup.setdefault(r.antecedent, []).append((r.consequent, r.confidence, r.lift))
    return lookup


def recommend(basket, rules, k=5, lookup=None):
    """
    Suggest up to k products for a basket.
    Returns a table: product, because_of, confidence, lift.
    """
    lookup = lookup if lookup is not None else rules_by_product(rules)
    in_basket = set(basket)
    best = {}
    for item in basket:
        for consequent, confidence, lift in lookup.get(item, []):
            if consequent in in_basket:
                continue
            current = best.get(consequent)
            if current is None or (confidence, lift) > (current[1], current[2]):
                best[consequent] = (item, confidence, lift)
    ranked = sorted(best.items(), key=lambda kv: (-kv[1][1], -kv[1][2]))[:k]
    return pd.DataFrame(
        [
            {"product": product, "because_of": source, "confidence": conf, "lift": lift}
            for product, (source, conf, lift) in ranked
        ],
        columns=["product", "because_of", "confidence", "lift"],
    )


def hit_rate(test_transactions, rules, support, k=5, seed=42):
    """
    Hide one product from each test basket (with 2+ products) and check whether it is
    in the top k suggestions. Compares the rule-based recommender with a simple
    baseline that always suggests the most popular products.
    """
    rng = random.Random(seed)
    lookup = rules_by_product(rules)
    popular = list(support.index)
    tested = rule_hits = popular_hits = 0
    for basket in test_transactions:
        if len(basket) < 2:
            continue
        hidden = rng.choice(basket)
        rest = [i for i in basket if i != hidden]
        suggested = list(recommend(rest, rules, k, lookup)["product"])
        # fill any empty slots with popular products, so both methods suggest k items
        for item in popular:
            if len(suggested) >= k:
                break
            if item not in rest and item not in suggested:
                suggested.append(item)
        top_popular = [i for i in popular if i not in rest][:k]
        tested += 1
        rule_hits += hidden in suggested
        popular_hits += hidden in top_popular
    return {
        "baskets_tested": tested,
        "rules_hit_rate_pct": round(rule_hits / max(tested, 1) * 100, 1),
        "popularity_hit_rate_pct": round(popular_hits / max(tested, 1) * 100, 1),
    }