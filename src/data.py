"""Loading and summarising the grocery transaction data."""

import csv

import pandas as pd


def load_transactions(path):
    """Read the CSV file and return a list of baskets (each basket is a list of products)."""
    transactions = []
    with open(path, newline="", encoding="utf-8") as file:
        for row in csv.reader(file):
            basket = sorted({item.strip().lower() for item in row if item.strip()})
            if basket:
                transactions.append(basket)
    return transactions


def item_support(transactions):
    """Share of baskets containing each product, from most to least common."""
    counts = {}
    for basket in transactions:
        for item in basket:
            counts[item] = counts.get(item, 0) + 1
    support = pd.Series(counts, name="support") / len(transactions)
    return support.sort_values(ascending=False)


def basket_sizes(transactions):
    """Number of products in each basket."""
    return pd.Series([len(basket) for basket in transactions], name="basket_size")


def dataset_summary(transactions):
    """Basic numbers describing the dataset."""
    sizes = basket_sizes(transactions)
    return {
        "baskets": len(transactions),
        "unique_products": len({item for basket in transactions for item in basket}),
        "average_basket_size": float(round(sizes.mean(), 2)),
        "single_item_baskets_pct": float(round((sizes == 1).mean() * 100, 1)),
    }