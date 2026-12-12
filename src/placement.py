"""
Stage 2: the rule-based placement algorithm.

The store is a grid of zones with the entrance at the bottom-left corner.
Products are assigned to zones greedily, strongest pairs first.

Two modes:
  unconstrained  association strength only
  constrained    adds four practical rules:
    C1 food and non-food products never share a zone
    C2 the best-selling products go to the zones furthest from the entrance
    C3 same-category pairs do not drive placement (they are shelved together anyway)
    C4 all frozen products share one freezer zone, next to the entrance and checkout

This is a heuristic: it gives a good, explainable layout, not a mathematically
optimal one.
"""

import math
from collections import Counter
from dataclasses import dataclass, field


@dataclass(frozen=True)
class StoreConfig:
    key: str
    name: str
    n_items: int | None  # None = every product in the data
    rows: int
    cols: int
    capacity_slack: float = 1.2  # zones get 20% spare room
    n_staples: int = 3


SCENARIOS = {
    "small": StoreConfig("small", "Small departmental store", 60, 2, 3),
    "large": StoreConfig("large", "Larger departmental store", None, 3, 4),
}


@dataclass
class Zone:
    zid: int
    row: int
    col: int
    distance: int  # steps from the entrance
    capacity: int
    group: str | None = None
    items: list = field(default_factory=list)

    @property
    def free(self):
        return self.capacity - len(self.items)

    @property
    def name(self):
        return f"Zone {self.zid}"


@dataclass
class Layout:
    config: StoreConfig
    constrained: bool
    zones: list
    item_zone: dict
    staples: list
    pair_status_counts: dict
    driving_pairs: int
    forced_placements: list
    method: str = "Rule-based"
    freezer_zone: int | None = None

    def zone_of(self, item):
        return self.zones[self.item_zone[item] - 1]

    def zone_label(self, zone, categories):
        """The most common category in a zone, used as its display label."""
        if not zone.items:
            return "Empty"
        return Counter(categories[i] for i in zone.items).most_common(1)[0][0]


def make_zones(config, n_items):
    """Create the grid. Zone 1 is closest to the entrance (bottom-left)."""
    capacity = math.ceil(n_items / (config.rows * config.cols) * config.capacity_slack)
    cells = []
    for r in range(config.rows):
        for c in range(config.cols):
            distance = (config.rows - 1 - r) + c
            cells.append((distance, c, r))
    cells.sort()
    return [
        Zone(zid=k + 1, row=r, col=c, distance=d, capacity=capacity)
        for k, (d, c, r) in enumerate(cells)
    ]


def zone_gap(z1, z2):
    """Steps between two zones: 0 = same zone, 1 = neighbours."""
    return abs(z1.row - z2.row) + abs(z1.col - z2.col)


def classify_pair(a, b, categories, groups):
    if groups[a] != groups[b]:
        return "incompatible"  # food with non-food
    if categories[a] == categories[b]:
        return "redundant"  # already shelved together by category
    return "useful"


def reserve_non_food_zones(zones, items, groups):
    """
    C1: mark zones on the right-hand side for non-food products and the rest for food.
    If that leaves too little shelf space for one of the groups, its zones get bigger.
    """
    non_food = [i for i in items if groups[i] == "non_food"]
    capacity = zones[0].capacity
    n_reserved = 0
    if non_food:
        n_reserved = min(math.ceil(len(non_food) / capacity), len(zones) - 1)
    for z in sorted(zones, key=lambda z: (-z.col, z.distance))[:n_reserved]:
        z.group = "non_food"
    for z in zones:
        if z.group is None:
            z.group = "food"
    for group in ("food", "non_food"):
        group_zones = [z for z in zones if z.group == group]
        needed = sum(1 for i in items if groups[i] == group)
        if group_zones and needed:
            per_zone = math.ceil(needed / len(group_zones))
            for z in group_zones:
                z.capacity = max(z.capacity, per_zone)


def select_items(support, config):
    """The products this store carries: its best-selling n products."""
    items = list(support.index)
    return items if config.n_items is None else items[: config.n_items]


def build_layout(support, pairs, category_table, config, constrained):
    items = select_items(support, config)
    item_set = set(items)
    categories = dict(zip(category_table["item"], category_table["category"]))
    groups = dict(zip(category_table["item"], category_table["group"]))

    # Keep only pairs where the store carries both products
    pairs = pairs[pairs["item_a"].isin(item_set) & pairs["item_b"].isin(item_set)].copy()
    lift = {}
    for p in pairs.itertuples():
        lift[(p.item_a, p.item_b)] = p.lift
        lift[(p.item_b, p.item_a)] = p.lift

    pairs["status"] = [
        classify_pair(a, b, categories, groups)
        for a, b in zip(pairs["item_a"], pairs["item_b"])
    ]
    status_counts = pairs["status"].value_counts().to_dict()
    driving = pairs[pairs["status"] == "useful"] if constrained else pairs
    driving = driving.sort_values(["lift", "support"], ascending=False)

    zones = make_zones(config, len(items))
    item_zone, forced = {}, []
    frozen = [i for i in items if categories[i] == "Frozen"]
    freezer = None

    def place(item, zone):
        zone.items.append(item)
        item_zone[item] = zone.zid
        if zone.group is None:
            zone.group = groups[item]

    def frozen_left():
        return sum(1 for i in frozen if i not in item_zone)

    def allowed(item, zone, room=1):
        if zone.free < room:
            return False
        if not constrained:
            return True
        if zone.group is not None and zone.group != groups[item]:
            return False
        if freezer is not None:
            if categories[item] == "Frozen":
                return zone is freezer
            if zone is freezer:
                # keep enough space in the freezer zone for the frozen products
                return zone.free - room >= frozen_left()
        return True

    def affinity(item, zone):
        """Total lift between a product and everything already in a zone."""
        return sum(lift.get((item, other), 0) for other in zone.items)

    def same_category(item, zone):
        return sum(categories[other] == categories[item] for other in zone.items)

    def best_zone(new_items, candidates):
        options = [
            z for z in candidates
            if all(allowed(i, z, room=len(new_items)) for i in new_items)
        ]
        if not options:
            return None

        def score(z):
            link = sum(affinity(i, z) for i in new_items)
            cat = sum(same_category(i, z) for i in new_items) if constrained else 0
            return (link, cat, z.free)

        return max(options, key=score)

    staples = []
    if constrained:
        # C1: reserve zones on the right-hand side for non-food products
        reserve_non_food_zones(zones, items, groups)

        # C4: the food zone nearest the entrance (and checkout) becomes the freezer zone,
        # made big enough to hold every frozen product
        food_zones = [z for z in zones if z.group == "food"]
        if frozen and len(food_zones) > 1:
            freezer = min(food_zones, key=lambda z: (z.distance, z.col))
            freezer.capacity = max(freezer.capacity, len(frozen))

        # C2: best-selling food products go to the zones furthest from the entrance
        staples = [
            i for i in items if groups[i] == "food" and categories[i] != "Frozen"
        ][: config.n_staples]
        back_zones = sorted(
            [z for z in food_zones if z is not freezer],
            key=lambda z: (-z.distance, z.col),
        )
        for k, item in enumerate(staples):
            place(item, back_zones[k % len(back_zones)])

    # Greedy pass over the pairs, strongest first
    for p in driving.itertuples():
        a, b = p.item_a, p.item_b
        a_placed, b_placed = a in item_zone, b in item_zone
        if a_placed and b_placed:
            continue
        if not a_placed and not b_placed:
            zone = best_zone([a, b], zones)
            if zone:
                place(a, zone)
                place(b, zone)
            continue

        placed, other = (a, b) if a_placed else (b, a)
        home = zones[item_zone[placed] - 1]
        if allowed(other, home):
            place(other, home)
            continue
        neighbour = best_zone([other], [z for z in zones if zone_gap(z, home) == 1])
        if neighbour:
            place(other, neighbour)

    # Final pass: products that are still unplaced (frozen ones first, so they fit)
    remaining = [i for i in items if i not in item_zone]
    remaining.sort(key=lambda i: categories[i] != "Frozen")
    for item in remaining:
        zone = best_zone([item], zones)
        if zone is None:  # no allowed zone has room: break a rule and record it
            zone = max(zones, key=lambda z: z.free)
            forced.append(item)
        place(item, zone)

    return Layout(
        config=config,
        constrained=constrained,
        zones=zones,
        item_zone=item_zone,
        staples=staples,
        pair_status_counts=status_counts,
        driving_pairs=len(driving),
        forced_placements=forced,
        method="Rule-based + constraints" if constrained else "Rule-based",
        freezer_zone=freezer.zid if freezer else None,
    )


def explain_item(item, layout, pairs, categories):
    """A plain-language reason for where a product was placed."""
    zone = layout.zone_of(item)
    if item in layout.staples:
        return (
            f"{item.capitalize()} is one of the most-bought products, so it sits in "
            f"{zone.name} at the back of the store. Customers who come for it walk "
            "past other sections on the way."
        )

    freezer_note = ""
    if layout.freezer_zone == zone.zid and categories[item] == "Frozen":
        freezer_note = (
            f"{item.capitalize()} needs a freezer, so it is in {zone.name}, the freezer "
            "section next to the entrance and checkout. "
        )

    related = pairs[(pairs["item_a"] == item) | (pairs["item_b"] == item)]
    best = None
    for p in related.sort_values("lift", ascending=False).itertuples():
        partner = p.item_b if p.item_a == item else p.item_a
        if partner not in layout.item_zone:
            continue
        gap = zone_gap(zone, layout.zone_of(partner))
        if gap <= 1:
            conf = p.conf_a_to_b if p.item_a == item else p.conf_b_to_a
            best = (partner, gap, conf, p.lift)
            break

    if best is None:
        if freezer_note:
            return freezer_note.strip()
        return (
            f"{item.capitalize()} has no strong buying link in the data, so it was "
            f"placed in {zone.name} with similar products."
        )

    partner, gap, conf, lift_value = best
    if gap == 0:
        where = "in the same zone"
    else:
        where = f"next door in {layout.zone_of(partner).name}"
    if conf is not None and not (isinstance(conf, float) and math.isnan(conf)):
        evidence = f"{conf:.0%} of baskets with {item} also contain {partner}"
    else:
        evidence = f"{item} and {partner} are often bought together"
    if freezer_note:
        return (
            f"{freezer_note}It also suits the zone: {evidence}, which is "
            f"{lift_value:.1f} times more often than chance. "
            f"{partner.capitalize()} is {where}."
        )
    return (
        f"{item.capitalize()} is in {zone.name} because {evidence}, which is "
        f"{lift_value:.1f} times more often than chance. "
        f"{partner.capitalize()} is {where}."
    )