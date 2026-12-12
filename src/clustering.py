"""
ML layout: spectral clustering of products into zones.

Spectral clustering is an unsupervised machine learning method. It treats products as
points in a network, where the link between two products is their lift, and splits the
network into groups of products that are strongly bought together.

Steps:
  1. Build an affinity matrix: one row and column per product, lift where a pair exists.
  2. Cluster food and non-food products separately (so the ML layout also keeps C1),
     one cluster per zone of that type.
  3. Balance the clusters: a zone has limited shelf space, so the weakest members of an
     over-full cluster move to the cluster they are most linked to that still has room.
  4. Place clusters on the floor so strongly linked clusters sit in neighbouring zones.
"""

import numpy as np
from sklearn.cluster import SpectralClustering

from .placement import (
    Layout,
    make_zones,
    reserve_non_food_zones,
    select_items,
    zone_gap,
)

SEED = 42  # fixed so the results are the same every run
BACKGROUND = 0.01  # tiny link between all products so the network has no isolated parts


def link_matrix(items, pairs):
    """Lift between every two products (0 where no rule was found)."""
    index = {item: k for k, item in enumerate(items)}
    matrix = np.zeros((len(items), len(items)))
    for p in pairs.itertuples():
        if p.item_a in index and p.item_b in index:
            i, j = index[p.item_a], index[p.item_b]
            matrix[i, j] = matrix[j, i] = p.lift
    return matrix


def spectral_clusters(links, n_clusters):
    """Group products into n_clusters using spectral clustering."""
    n = len(links)
    if n <= n_clusters:
        return list(range(n))
    affinity = links + BACKGROUND
    np.fill_diagonal(affinity, 0)
    model = SpectralClustering(
        n_clusters=n_clusters, affinity="precomputed", random_state=SEED
    )
    return model.fit_predict(affinity).tolist()


def balance(labels, links, n_clusters, capacity):
    """Move the weakest members out of over-full clusters. Returns lists of indices."""
    clusters = [[] for _ in range(n_clusters)]
    for i, label in enumerate(labels):
        clusters[label].append(i)

    def strength(i, members):
        return sum(links[i, j] for j in members if j != i)

    overflow, forced = [], []
    for members in clusters:
        while len(members) > capacity:
            weakest = min(members, key=lambda i: strength(i, members))
            members.remove(weakest)
            overflow.append(weakest)

    for i in overflow:
        open_clusters = [c for c in clusters if len(c) < capacity]
        if open_clusters:
            target = max(open_clusters, key=lambda c: (strength(i, c), -len(c)))
        else:
            target = min(clusters, key=len)
            forced.append(i)
        target.append(i)
    return clusters, forced


def cluster_links(c1, c2, links):
    return sum(links[i, j] for i in c1 for j in c2)


def map_to_zones(clusters, zones, links):
    """Put clusters on zones so that strongly linked clusters are neighbours."""
    order = sorted(range(len(clusters)), key=lambda k: -len(clusters[k]))
    free = sorted(zones, key=lambda z: z.distance)
    placed = {}  # zone id -> cluster index
    by_id = {z.zid: z for z in zones}
    for k in order:

        def score(zone, k=k):
            near = [
                cluster_links(clusters[k], clusters[c], links)
                for zid, c in placed.items()
                if zone_gap(by_id[zid], zone) == 1
            ]
            return (sum(near), -zone.distance)

        zone = max(free, key=score)
        free.remove(zone)
        placed[zone.zid] = k
    return placed


def build_cluster_layout(support, pairs, category_table, config):
    items = select_items(support, config)
    groups = dict(zip(category_table["item"], category_table["group"]))
    zones = make_zones(config, len(items))

    # Same food / non-food zone split as the rule-based layout (C1)
    reserve_non_food_zones(zones, items, groups)
    non_food = [i for i in items if groups[i] == "non_food"]
    food = [i for i in items if groups[i] == "food"]

    item_zone, forced = {}, []
    for group, group_items in (("food", food), ("non_food", non_food)):
        group_zones = [z for z in zones if z.group == group]
        if not group_items or not group_zones:
            continue
        links = link_matrix(group_items, pairs)
        labels = spectral_clusters(links, len(group_zones))
        capacity = group_zones[0].capacity
        clusters, forced_idx = balance(labels, links, len(group_zones), capacity)
        forced += [group_items[i] for i in forced_idx]
        for zid, k in map_to_zones(clusters, group_zones, links).items():
            zone = zones[zid - 1]
            for i in clusters[k]:
                zone.items.append(group_items[i])
                item_zone[group_items[i]] = zid

    item_set = set(items)
    used = pairs[pairs["item_a"].isin(item_set) & pairs["item_b"].isin(item_set)]
    return Layout(
        config=config,
        constrained=False,
        zones=zones,
        item_zone=item_zone,
        staples=[],
        pair_status_counts={},
        driving_pairs=len(used),
        forced_placements=forced,
        method="ML clustering",
    )