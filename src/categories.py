"""Assigning each product to a category, used by the placement constraints."""

from pathlib import Path

import pandas as pd

# Each category belongs to a group: "food" or "non_food".
CATEGORY_GROUP = {
    "Fruit & vegetables": "food",
    "Dairy & eggs": "food",
    "Bakery": "food",
    "Meat & fish": "food",
    "Frozen": "food",
    "Drinks": "food",
    "Snacks & sweets": "food",
    "Packaged food": "food",
    "Other": "food",
    "Household & cleaning": "non_food",
    "Personal care": "non_food",
    "Other non-food": "non_food",
}

# Rules are checked from top to bottom; the first match wins.
# Specific rules come first, e.g. "frozen vegetables" must match Frozen
# before it can match Fruit & vegetables.
KEYWORD_RULES = [
    ("Personal care", ["hygiene", "cosmetic", "make up", "skin care", "sanitary", "soap",
                       "dental", "rubbing alcohol", "hair spray", "nail", "deodor",
                       "shaving", "toothpaste"]),
    ("Household & cleaning", ["detergent", "cleaner", "softener", "dish", "napkin",
                              "kitchen towels", "toilet", "decalcifier", "house keeping",
                              "cat food", "dog food", "pet care", "candle", "light bulb",
                              "kitchen utensil", "cookware", "preservation products"]),
    ("Other non-food", ["newspaper", "magazine", "photo", "film", "flower", "pot plant",
                        "potted plant", "sound storage", "battery", "batteries",
                        "stationery", "toy", "shopping bags", "frying pan"]),
    ("Frozen", ["frozen", "ice cream"]),
    ("Drinks", ["beer", "wine", "water", "soda", "juice", "coffee", "tea", "liquor",
                "spirits", "beverage", "rum", "whisky", "brandy", "liqueur", "prosecco",
                "drink"]),
    ("Snacks & sweets", ["chocolate", "candy", "chewing gum", "snack", "popcorn", "waffles",
                         "cake bar", "specialty bar", "tidbits", "nuts", "biscuit",
                         "cookie", "marshmallow"]),
    ("Packaged food", ["canned", "pickled", "condensed", "instant", "baby food", "soups",
                       "sauces", "ketchup", "mustard", "mayonnaise", "spices", "jam",
                       "honey", "sweet spreads", "cereals", "baking powder", "flour",
                       "sugar", "salt", "rice", "pasta", "oil", "vinegar", "specialty fat",
                       "dressing", "finished products", "syrup", "sweetener"]),
    ("Bakery", ["bread", "rolls/buns", "pastry", "zwieback", "cake", "bakery"]),
    ("Dairy & eggs", ["milk", "yogurt", "cheese", "cream", "curd", "butter", "quark",
                      "dessert", "margarine", "eggs", "dairy"]),
    ("Meat & fish", ["meat", "beef", "pork", "chicken", "sausage", "ham", "frankfurter",
                     "turkey", "fish", "liver", "salami", "poultry", "bacon"]),
    ("Fruit & vegetables", ["fruit", "vegetable", "berries", "grapes", "onion", "herbs",
                            "potato", "citrus", "tropical", "mushroom", "salad", "lettuce"]),
]


def categorise(item):
    """Return the category of one product, based on keywords in its name."""
    name = item.lower()
    for category, keywords in KEYWORD_RULES:
        if any(keyword in name for keyword in keywords):
            return category
    return "Other"


def build_category_table(items, override_path="data/item_categories.csv"):
    """
    Return a table with columns: item, category, group.
    If data/item_categories.csv exists, its categories replace the keyword guesses.
    """
    overrides = {}
    if Path(override_path).exists():
        df = pd.read_csv(override_path)
        overrides = dict(zip(df["item"].str.lower(), df["category"]))

    rows = []
    for item in items:
        category = overrides.get(item, categorise(item))
        if category not in CATEGORY_GROUP:
            category = "Other"
        rows.append({"item": item, "category": category, "group": CATEGORY_GROUP[category]})
    return pd.DataFrame(rows)