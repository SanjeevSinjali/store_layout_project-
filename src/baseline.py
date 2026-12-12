"""
Baseline layout: products grouped by category only, as many stores arrange them today.

It uses no purchase data at all. Comparing against it shows what the data-driven
layouts add beyond category-based intuition (Hypothesis 1).
"""

from .categories import CATEGORY_GROUP
from .placement import Layout, make_zones, reserve_non_food_zones, select_items

CATEGORY_ORDER = list(CATEGORY_GROUP)


def build_category_layout(support, pairs, category_table, config):
    items = select_items(support, config)
    categories = dict(zip(category_table["item"], category_table["category"]))
    groups = dict(zip(category_table["item"], category_table["group"]))
    zones = make_zones(config, len(items))

    # Same food / non-food zone split as the other layouts
    reserve_non_food_zones(zones, items, groups)

    # Fill zones in order, one category after another, best sellers first
    item_zone, forced = {}, []
    for group in ("food", "non_food"):
        group_items = sorted(
            (i for i in items if groups[i] == group),
            key=lambda i: (CATEGORY_ORDER.index(categories[i]), -support[i]),
        )
        group_zones = [z for z in zones if z.group == group]
        k = 0
        for item in group_items:
            while k < len(group_zones) - 1 and group_zones[k].free <= 0:
                k += 1
            zone = group_zones[k]
            if zone.free <= 0:
                forced.append(item)
            zone.items.append(item)
            item_zone[item] = zone.zid

    return Layout(
        config=config,
        constrained=False,
        zones=zones,
        item_zone=item_zone,
        staples=[],
        pair_status_counts={},
        driving_pairs=0,
        forced_placements=forced,
        method="Category-based (baseline)",
    )