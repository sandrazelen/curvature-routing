"""Generate the fixed family split and masked graphs for link prediction."""

import argparse
import csv
import json
import random
from collections import Counter, defaultdict
from itertools import combinations, product
from pathlib import Path

import networkx as nx

from .curvatures import ollivier_curvature
from .graph_helpers import (
    bipyramid, boundary_classes, hyperbolic_patch, join_with_two_bridges, joined, prepare,
)

HERE = Path(__file__).resolve().parents[1]
SEED = 1729
HOLDOUT = 0.15
PLACEMENTS = 10
PLACEMENTS_PER_CENTER = 3
REGIONS = ("Spherical", "Euclidean", "Hyperbolic")
VALIDATION_BIPYRAMID = "9-gonal bipyramid"
SIMPLE_TRIANGLE = Path("results/trianglebridge/simpletriangle")
SPLITS = {
    "train": (
        ("Icosahedron", "8-gonal bipyramid", "10-gonal bipyramid", "12-gonal bipyramid"),
        ("6×6", "5×8", "6×7", "L-shaped larger"),
        ("8-4 trim 5/8", "8-4 trim 1/2", "5-6 untrimmed"),
    ),
    "validation": (
        ("Cuboctahedron", VALIDATION_BIPYRAMID),
        ("5×9", "L-shaped smaller"),
        ("6-4 trim 1/4", "7-4 trim 1/2"),
    ),
    "test": (
        ("Square orthobicupola", "Gyroelongated triangular cupola"),
        ("4×12", "Stepped"),
        ("5-4 untrimmed", "4-6 trim 5/8"),
    ),
}
FOOTPRINTS = {
    "6×6": (6,) * 6, "5×8": (8,) * 5, "6×7": (7,) * 6,
    "5×9": (9,) * 5, "4×12": (12,) * 4,
    "L-shaped larger": (8,) * 4 + (4,) * 4,
    "L-shaped smaller": (7,) * 4 + (4,) * 3,
    "Stepped": (7, 7, 6, 6, 5, 5, 4),
}
PATCHES = {
    "8-4 trim 5/8": (8, 4, 4, 5), "8-4 trim 1/2": (8, 4, 4, 4),
    "5-6 untrimmed": (5, 6, 5, 0), "6-4 trim 1/4": (6, 4, 4, 2),
    "7-4 trim 1/2": (7, 4, 4, 4), "5-4 untrimmed": (5, 4, 4, 0),
    "4-6 trim 5/8": (4, 6, 6, 5),
}


def cupola(sides, *, bicupola=False):
    graph = nx.Graph()
    nx.add_cycle(graph, [(0, i) for i in range(sides)])
    nx.add_cycle(graph, [(1, i) for i in range(2 * sides)])
    graph.add_edges_from(((0, i), (1, 2*i + j)) for i in range(sides) for j in (0, 1))
    if bicupola:
        nx.add_cycle(graph, [(2, i) for i in range(sides)])
        graph.add_edges_from(((2, i), (1, 2*i + j)) for i in range(sides) for j in (0, 1))
    else:
        nx.add_cycle(graph, [(2, i) for i in range(2 * sides)])
        graph.add_edges_from(((1, i), (2, (i+j) % (2*sides)))
                             for i in range(2 * sides) for j in (0, 1))
    return graph


def footprint(widths):
    graph = nx.grid_2d_graph(len(widths), max(widths))
    graph.remove_nodes_from([(row, col) for row, col in graph if col >= widths[row]])
    for row, col in graph:
        graph.nodes[row, col].update(row=row, column=col, interior=graph.degree[row, col] == 4)
    return graph


def templates():
    spheres = {
        "Icosahedron": nx.icosahedral_graph(),
        "Cuboctahedron": nx.line_graph(nx.cubical_graph()),
        "Square orthobicupola": cupola(4, bicupola=True),
        "Gyroelongated triangular cupola": cupola(3),
    }
    spheres.update({f"{n}-gonal bipyramid": bipyramid(n) for n in (8, 9, 10, 12)})
    for graph in spheres.values():
        assert nx.check_planarity(graph)[0]
        nx.set_node_attributes(graph, True, "interior")
    grids = {name: footprint(widths) for name, widths in FOOTPRINTS.items()}
    patches = {name: hyperbolic_patch(depth, trim, sides=p, tiles_per_vertex=q)
               for name, (p, q, depth, trim) in PATCHES.items()}
    return tuple({name: prepare(graph, region) for name, graph in family.items()}
                 for region, family in zip(REGIONS, (spheres, grids, patches)))


def histogram(graph, region):
    return Counter(data["ollivier_ricci"] for _, _, data in graph.edges(data=True)
                   if data["region"] == region and data["interior"])


def mask_edges(complete, rng, *, recompute_curvature=True):
    observed = complete.copy()
    labels = {}
    removed = set()
    for region in REGIONS:
        candidates = sorted(tuple(sorted((u, v))) for u, v, data in complete.edges(data=True)
                            if data["region"] == region and data["interior"])
        budget = int(len(candidates) * HOLDOUT + 0.5)
        rng.shuffle(candidates)
        positive = []
        for u, v in candidates:
            attrs = observed.edges[u, v].copy()
            observed.remove_edge(u, v)
            if nx.has_path(observed, u, v):
                positive.append((u, v))
                removed.update((u, v))
                if len(positive) == budget:
                    break
            else:
                observed.add_edge(u, v, **attrs)
        if len(positive) != budget:
            raise ValueError(f"{region} has insufficient removable interior edges")
        nodes = sorted(n for n, data in complete.nodes(data=True)
                       if data["region"] == region and data["interior"])
        negative = rng.sample([(u, v) for u, v in combinations(nodes, 2)
                               if not complete.has_edge(u, v)], budget)
        labels[region] = dict(interior_edges=len(candidates), positives=positive, negatives=negative)

    if not recompute_curvature:
        return observed, labels

    # A changed transport distance uses a removed edge on an old path of at
    # most three hops. One end of that edge is within two hops of a measured
    # endpoint, including the step from the endpoint to its transport support.
    nearby = {node for endpoint in removed
              for node in nx.single_source_shortest_path_length(complete, endpoint, cutoff=2)}
    affected = {tuple(sorted((u, v))) for u in nearby for v in observed[u]}
    sources = {node for edge in affected for node in edge}
    sources.update(neighbor for node in tuple(sources) for neighbor in observed[node])
    distances = {node: nx.single_source_shortest_path_length(observed, node, cutoff=3)
                 for node in sources}
    for u, v in affected:
        observed.edges[u, v]["ollivier_ricci"] = round(
            ollivier_curvature(observed, u, v, distances), 12
        )
    return observed, labels


def write_report(prepared, summaries, holdings, destination, center_counts, *, simple_triangle=False):
    varying = bool(center_counts)
    placements = PLACEMENTS_PER_CENTER * len(REGIONS) if varying else PLACEMENTS
    placement_description = (
        "Each graph has two bridges. One region is the center and has two distinct attachment "
        "vertices, one linked to each of the other regions. Each template combination has "
        f"{PLACEMENTS_PER_CENTER} placements per center. "
        "Grid and hyperbolic attachments use boundary vertices. Spherical attachments can use "
        "any vertex."
        if varying else
        "One edge joins the spherical region to the grid boundary and one joins a different "
        "spherical vertex to the hyperbolic boundary."
    )
    if simple_triangle:
        placement_description = (
            "Each graph has three bridges, one for each region pair. Each region uses two "
            "distinct attachment vertices. Grid and hyperbolic attachments use boundary "
            "vertices. Spherical attachments can use any vertex."
        )
    lines = [
        "# Final graph generation and link-prediction split", "",
        f"Generation and edge sampling use separate random number generators initialized with "
        f"the fixed seed **{SEED}**. Each combination has **{placements}** bridge placements. "
        f"{placement_description} The 9-gonal validation bipyramid "
        f"uses separate streams initialized with seed **{SEED + 1}**.", "",
        "| Split | Region combinations | Graphs |", "|---|---:|---:|",
    ]
    for split, options in SPLITS.items():
        count = len(list(product(*options)))
        lines.append(f"| {split} | {count} | {count * placements} |")
    if varying:
        lines.extend(["", "| Split | Spherical center | Euclidean center | Hyperbolic center |",
                      "|---|---:|---:|---:|"])
        for split in SPLITS:
            counts = " | ".join(str(center_counts[split, region]) for region in REGIONS)
            lines.append(f"| {split} | {counts} |")
    lines.extend([
        "", "## Regional templates", "",
        "Counts and standalone distributions describe half-idle Ollivier–Ricci curvature before "
        "bridges and masking. The joined columns pool interior edges of complete joined graphs "
        "within each template. Each distribution entry is an edge count at the listed curvature. "
        "Interior status is assigned from the original geometry. All polyhedron vertices qualify, "
        "grid vertices need all four lattice neighbors, and patch vertices need all incident tiles.", "",
    ])
    for region, graphs in zip(REGIONS, prepared):
        lines.extend([f"### {region}", "",
                      "| Template | Split | Construction | Interior edges | Standalone distribution | Joined mean | Joined − / 0 / + |",
                      "|---|---|---|---:|---|---:|---|"])
        for name, graph in graphs.items():
            split = next(split for split, options in SPLITS.items() if any(name in names for names in options))
            counts = histogram(graph, region)
            full = summaries[region, name]
            total = full.total()
            average = sum(v * n for v, n in full.items()) / total
            signs = " / ".join(f"{sum(n for v, n in full.items() if (v > 0) - (v < 0) == sign) / total:.1%}"
                               for sign in (-1, 0, 1))
            distribution = ", ".join(f"{n} at {v:+.4g}" if v else f"{n} at 0"
                                     for v, n in sorted(counts.items()))
            if region == "Euclidean":
                construction = "Row widths " + ", ".join(map(str, FOOTPRINTS[name]))
            elif region == "Hyperbolic":
                p, q, depth, trim = PATCHES[name]
                construction = f"{{{p},{q}}}, depth {depth}, outer trim {trim}/8"
            else:
                construction = "Closed polyhedron"
            lines.append(f"| {name} | {split} | {construction} | {counts.total()} | "
                         f"{distribution} | {average:.4f} | {signs} |")
        lines.append("")
    lines.extend([
        "## Edge labels and observed graphs", "",
        "Hold out 15% of the original interior edges **separately for each region in each graph**, "
        "rounded to the nearest whole edge with ties rounded up. Select positives in seeded "
        "shuffled order and skip removals that would disconnect the graph. "
        f"{'All' if simple_triangle else 'Both'} region bridges "
        "remain visible. Sample an equal number of negatives without replacement from interior "
        "vertex pairs in the same region that were absent from the complete graph.", "",
        "| Split | Region | Original interior edges | Held-out positives | Realized rate |",
        "|---|---|---:|---:|---:|",
    ])
    for (split, region), (total, held) in holdings.items():
        lines.append(f"| {split} | {region} | {total:,} | {held:,} | {held/total:.2%} |")
    lines.extend([
        "", "Each split directory contains `labels.jsonl` and compressed GraphML observed graphs. "
        "Use the same edge labels for both model variants. GraphML curvature is calculated from "
        "the observed graph. Geometry labels, coordinates, and node IDs are metadata. Leave them "
        "out of both feature sets for a topology-only curvature comparison.", "",
        "Regenerate with `python main.py generate --layout "
        + ("triangle" if simple_triangle else "rotating-center" if varying else "spherical-center")
        + "` from the repository root.", "",
    ])
    filename = "dataset_summary.md" if destination == HERE else "README.md"
    (destination / filename).write_text("\n".join(lines), encoding="utf-8")


def attachment_vertices(regions):
    return [list(regions[0]), *(
        [node for node, data in graph.nodes(data=True) if not data["interior"]]
        for graph in regions[1:]
    )]


def triangle_placements(regions, rng):
    eligible = attachment_vertices(regions)
    seen = set()
    while len(seen) < PLACEMENTS:
        (s_grid, s_patch), (g_sphere, g_patch), (h_sphere, h_grid) = (
            rng.sample(vertices, 2) for vertices in eligible
        )
        bridges = ((s_grid, g_sphere), (s_patch, h_sphere), (g_patch, h_grid))
        if bridges in seen:
            continue
        seen.add(bridges)
        graph = nx.compose_all(regions)
        graph.add_edges_from(bridges, region="Bridge", interior=False)
        distances = dict(nx.all_pairs_shortest_path_length(graph, cutoff=3))
        for u, v, attributes in graph.edges(data=True):
            attributes["ollivier_ricci"] = round(ollivier_curvature(graph, u, v, distances), 12)
        yield None, graph


def varying_center_placements(regions, combination_index, rng):
    eligible = attachment_vertices(regions)
    seen = set()
    for placement in range(PLACEMENTS_PER_CENTER * len(REGIONS)):
        center = (combination_index + placement) % len(REGIONS)
        leaves = [index for index in range(len(REGIONS)) if index != center]
        while True:
            center_nodes = rng.sample(eligible[center], 2)
            bridges = tuple((node, rng.choice(eligible[leaf]))
                            for node, leaf in zip(center_nodes, leaves))
            if bridges not in seen:
                seen.add(bridges)
                yield REGIONS[center], join_with_two_bridges(regions, bridges)
                break


def spherical_center_placements(sphere, grid, patch, rng):
    pairs = {}
    for first in sphere:
        for second, distance in nx.single_source_shortest_path_length(sphere, first).items():
            if distance:
                pairs.setdefault(distance, []).append((first, second))
    separations = sorted(pairs)
    boundary_pairs = list(product(boundary_classes(grid), boundary_classes(patch)))
    for placement, (grid_class, patch_class) in enumerate(rng.sample(boundary_pairs, PLACEMENTS)):
        endpoints = (*rng.choice(pairs[separations[placement % len(separations)]]),
                     rng.choice(grid_class), rng.choice(patch_class))
        yield "Spherical", joined(sphere, grid, patch, endpoints)


def collect_edge_statistics(graph, state, edge_counts):
    for _, _, edge in graph.edges(data=True):
        curvature = edge["ollivier_ricci"]
        for region in (edge["region"], "Entire graph"):
            edge_counts[state, region, "All"][curvature] += 1
            if edge["interior"]:
                edge_counts[state, region, "Interior"][curvature] += 1


def write_edge_statistics(destination, graph_count, edge_counts):
    with (destination / "regional_edge_statistics.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("mask_state", "region", "edge_scope", "graphs", "total_edges",
                         "edges_per_graph", "mean_curvature"))
        for (state, region, scope), counts in sorted(edge_counts.items()):
            total = counts.total()
            mean = sum(value * count for value, count in counts.items()) / total
            writer.writerow((state, region, scope, graph_count, total, total / graph_count, mean))


def main(*, varying_center=False, simple_triangle=False):
    destination = HERE
    if varying_center:
        destination = HERE / "results" / "twobridge" / "varying_center"
    elif simple_triangle:
        destination = HERE / SIMPLE_TRIANGLE
    if destination != HERE:
        destination.mkdir(parents=True, exist_ok=True)
    topology_rng = random.Random(SEED)
    mask_rng = random.Random(SEED)
    # Keep the existing bridge placements and edge masks stable across splits.
    extra_topology_rng = random.Random(SEED + 1)
    extra_mask_rng = random.Random(SEED + 1)
    prepared = templates()
    summaries, holdings = {}, {}
    center_counts = Counter()
    edge_counts = defaultdict(Counter)
    graph_count = 0
    combination_index = 0
    for region_index in range(3):
        assigned = [name for options in SPLITS.values() for name in options[region_index]]
        assert len(set(assigned)) == len(assigned) and set(assigned) == set(prepared[region_index])
    for split, options in SPLITS.items():
        output = destination / split
        output.mkdir(exist_ok=True)
        with (output / "labels.jsonl").open("w", encoding="utf-8") as manifest:
            for index, names in enumerate(product(*options), 1):
                is_added_template = names[0] == VALIDATION_BIPYRAMID
                placement_rng = extra_topology_rng if is_added_template else topology_rng
                edge_rng = extra_mask_rng if is_added_template else mask_rng
                seed = SEED + 1 if is_added_template else SEED
                regions = tuple(family[name] for family, name in zip(prepared, names))
                if simple_triangle:
                    placements = triangle_placements(regions, placement_rng)
                elif varying_center:
                    placements = varying_center_placements(regions, combination_index, placement_rng)
                else:
                    placements = spherical_center_placements(*regions, placement_rng)
                combination_index += 1
                for placement, (center, complete) in enumerate(placements, 1):
                    filename = f"{index:03d}_{placement:02d}.graphml.gz"
                    complete.graph.update(split=split, spherical=names[0], euclidean=names[1],
                                          hyperbolic=names[2], seed=seed, placement=placement)
                    if varying_center:
                        complete.graph["bridge_center"] = center
                        center_counts[split, center] += 1
                    for region, name in zip(REGIONS, names):
                        counts = histogram(complete, region)
                        assert 24 <= counts.total() <= 36
                        summaries.setdefault((region, name), Counter()).update(counts)
                    observed, labels = mask_edges(complete, edge_rng)
                    collect_edge_statistics(complete, "Before", edge_counts)
                    collect_edge_statistics(observed, "After", edge_counts)
                    graph_count += 1
                    for region, label in labels.items():
                        totals = holdings.setdefault((split, region), [0, 0])
                        totals[0] += label["interior_edges"]
                        totals[1] += len(label["positives"])
                    nx.write_graphml(observed, output / filename)
                    record = dict(graph=filename, templates=dict(zip(REGIONS, names)), regions=labels)
                    if varying_center:
                        record["bridge_center"] = center
                    manifest.write(json.dumps(record) + "\n")
                print(split, index, *names, flush=True)
    write_report(prepared, summaries, holdings, destination, center_counts,
                 simple_triangle=simple_triangle)
    write_edge_statistics(destination, graph_count, edge_counts)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    layouts = parser.add_mutually_exclusive_group()
    layouts.add_argument("--varying-center", action="store_true",
                        help="Generate the separate dataset with all three regions as potential centers")
    layouts.add_argument("--simple-triangle", action="store_true",
                         help="Generate the separate dataset with a bridge between each region pair")
    args = parser.parse_args()
    main(varying_center=args.varying_center, simple_triangle=args.simple_triangle)
