"""CPU-only GCN, common neighbors, and negative degree sum on the saved split.

Report experiments are available through main.py.
The NumPy GCN uses normalized adjacency with self-loops and Adam.
"""

import argparse
import csv
import json
import random
from collections import defaultdict

import networkx as nx
import numpy as np

from data.generate import HERE, REGIONS, SEED, SIMPLE_TRIANGLE, mask_edges
from data.curvatures import ollivier_curvature

TWO_BRIDGE_RESULTS = HERE / "results" / "twobridge" / "spherical_as_center"
VARYING_CENTER_DATASET = TWO_BRIDGE_RESULTS.with_name("varying_center")
MASK_SEEDS = tuple(range(SEED, SEED + 5))
HIDDEN = 16
METHODS = ("GCN", "Common neighbors", "Negative degree sum")


def load_graphs(split, *, dataset=HERE):
    directory = dataset / split
    with (directory / "labels.jsonl").open() as manifest:
        for line in manifest:
            record = json.loads(line)
            graph = nx.read_graphml(directory / record["graph"])
            complete = nx.Graph()
            complete.graph.update(graph.graph)
            complete.add_nodes_from(graph.nodes(data=True))
            complete.add_edges_from((u, v, {"interior": data["interior"], "region": data["region"]})
                                    for u, v, data in graph.edges(data=True))
            for region, pairs in record["regions"].items():
                complete.add_edges_from(pairs["positives"], interior=True, region=region)
            yield complete


class Example:
    def __init__(self, complete, rng, *, score_neighbors=False, masked=None, curvature=False,
                 curvature_std=False):
        visible, labels = (mask_edges(complete, rng, recompute_curvature=False)
                           if masked is None else masked)
        nodes = list(visible)
        ids = {node: index for index, node in enumerate(nodes)}
        self.degree = np.array([[visible.degree[node]] for node in nodes], dtype=float)
        inverse_sqrt = (self.degree[:, 0] + 1) ** -0.5
        self.neighbors = np.array([ids[v] for u in nodes for v in (u, *visible[u])])
        self.offsets = np.r_[0, np.cumsum(self.degree[:-1, 0].astype(int) + 1)]
        self.weights = (np.repeat(inverse_sqrt, self.degree[:, 0].astype(int) + 1)
                        * inverse_sqrt[self.neighbors])[:, None]
        self.features = self.aggregate(self.degree)
        self.curvature_features = None
        if curvature or curvature_std:
            distances = dict(nx.all_pairs_shortest_path_length(visible, cutoff=3))
            incident = np.zeros(len(nodes))
            edge_values = []
            for u, v in visible.edges:
                value = ollivier_curvature(visible, u, v, distances)
                left, right = ids[u], ids[v]
                incident[left] += value
                incident[right] += value
                if curvature_std:
                    edge_values.append((left, right, value))
            degree = self.degree[:, 0]
            mean = incident / degree
            self.curvature_features = self.aggregate(
                np.column_stack((degree, mean))
            )
            if curvature_std:
                squared_deviations = np.zeros(len(nodes))
                for left, right, value in edge_values:
                    squared_deviations[left] += (value - mean[left]) ** 2
                    squared_deviations[right] += (value - mean[right]) ** 2
                std = np.sqrt(squared_deviations / degree)
                self.incident_curvature = np.column_stack((mean, std))
                self.curvature_std_features = np.column_stack(
                    (self.curvature_features, self.aggregate(std[:, None]))
                )

        pairs, targets, self.groups, common = [], [], {}, []
        for region, label in labels.items():
            region_pairs = label["positives"] + label["negatives"]
            self.groups[region] = slice(len(pairs), len(pairs) + len(region_pairs))
            pairs.extend((ids[u], ids[v]) for u, v in region_pairs)
            targets.extend([1] * len(label["positives"]) + [0] * len(label["negatives"]))
            if score_neighbors:
                common.extend(sum(1 for _ in nx.common_neighbors(visible, u, v))
                              for u, v in region_pairs)
        self.left, self.right = np.asarray(pairs, dtype=int).reshape(-1, 2).T
        self.targets = np.asarray(targets)
        self.common = np.asarray(common)

    def aggregate(self, values):
        return np.add.reduceat(self.weights * values[self.neighbors], self.offsets, axis=0)


class AdamModel:
    def update_parameters(self, gradients, learning_rate=0.001):
        self.step += 1
        for parameter, grad, first, second in zip(
            self.parameters, gradients, self.first_moment, self.second_moment
        ):
            first[:] = 0.9 * first + 0.1 * grad
            second[:] = 0.999 * second + 0.001 * grad**2
            parameter -= learning_rate * (first / (1 - 0.9**self.step)) / (
                np.sqrt(second / (1 - 0.999**self.step)) + 1e-8
            )


class GCN(AdamModel):
    def __init__(self, rng, *, curvature=False, curvature_std=False):
        if curvature_std:
            self.feature_attribute, extra_inputs = "curvature_std_features", 2
        elif curvature:
            self.feature_attribute, extra_inputs = "curvature_features", 1
        else:
            self.feature_attribute, extra_inputs = "features", 0
        limit = np.sqrt(6 / (1 + HIDDEN))
        first = rng.uniform(-limit, limit, (1, HIDDEN))
        self.parameters = [
            np.vstack((first, np.zeros((extra_inputs, HIDDEN)))),
            np.zeros(HIDDEN),
            rng.uniform(-np.sqrt(3 / HIDDEN), np.sqrt(3 / HIDDEN), (HIDDEN, HIDDEN)),
            np.zeros(HIDDEN),
        ]
        self.first_moment = [np.zeros_like(value) for value in self.parameters]
        self.second_moment = [np.zeros_like(value) for value in self.parameters]
        self.step = 0

    def forward(self, graph):
        first, bias_first, second, bias_second = self.parameters
        inputs = getattr(graph, self.feature_attribute)
        preactivation = inputs @ first + bias_first
        features = graph.aggregate(np.maximum(preactivation, 0))
        embedding = features @ second + bias_second
        logits = np.sum(embedding[graph.left] * embedding[graph.right], axis=1)
        return logits, embedding, features, preactivation

    def train_step(self, graph):
        if not len(graph.targets):
            return
        logits, embedding, features, preactivation = self.forward(graph)
        probability = 1 / (1 + np.exp(-np.clip(logits, -60, 60)))
        residual = ((probability - graph.targets) / len(logits))[:, None]
        gradient = np.zeros_like(embedding)
        np.add.at(gradient, graph.left, residual * embedding[graph.right])
        np.add.at(gradient, graph.right, residual * embedding[graph.left])

        hidden_gradient = graph.aggregate(gradient @ self.parameters[2].T)
        hidden_gradient *= preactivation > 0
        inputs = getattr(graph, self.feature_attribute)
        gradients = (
            inputs.T @ hidden_gradient, hidden_gradient.sum(axis=0),
            features.T @ gradient, gradient.sum(axis=0),
        )
        self.update_parameters(gradients)



def ranking_metrics(targets, scores):
    """Compute tie-aware ROC-AUC and non-interpolated average precision."""
    order = np.argsort(-scores, kind="stable")
    ranked = targets[order]
    ends = np.r_[np.flatnonzero(np.diff(scores[order])), len(order) - 1]
    tp = np.cumsum(ranked)[ends]
    fp = ends + 1 - tp
    recall = tp / tp[-1]
    fpr = fp / fp[-1]
    precision = tp / (ends + 1)
    auc = np.sum(np.diff(np.r_[0, fpr]) * (recall + np.r_[0, recall[:-1]]) / 2)
    ap = np.sum(np.diff(np.r_[0, recall]) * precision)
    return float(auc), float(ap)


def plot_example(visible, labels, path, title):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    fig, axes = plt.subplots(1, 3, figsize=(15, 5), layout="constrained")
    for region, ax in zip(REGIONS, axes):
        subgraph = visible.subgraph([n for n, data in visible.nodes(data=True)
                                     if data["region"] == region])
        if region == "Euclidean":
            positions = {n: (data["column"], -data["row"]) for n, data in subgraph.nodes(data=True)}
        elif region == "Hyperbolic":
            positions = {n: (data["poincare_x"], data["poincare_y"])
                         for n, data in subgraph.nodes(data=True)}
        else:
            positions = nx.spring_layout(subgraph, seed=SEED)
        nx.draw_networkx_edges(subgraph, positions, ax=ax, edge_color="#a0a8b0", width=0.65)
        nx.draw_networkx_nodes(subgraph, positions, ax=ax, node_size=13, node_color="#394954")
        for key, color, style in (("negatives", "#e98500", "dashed"), ("positives", "#c92532", "solid")):
            nx.draw_networkx_edges(subgraph, positions, ax=ax, edgelist=labels[region][key],
                                   edge_color=color, style=style, width=2.2)
        ax.set_title(region)
        ax.set_aspect("equal")
        ax.set_axis_off()
    fig.suptitle(title)
    fig.legend(handles=[
        Line2D([], [], color="#a0a8b0", label="Visible regional edge"),
        Line2D([], [], color="#c92532", linewidth=2, label="Masked original edge"),
        Line2D([], [], color="#e98500", linewidth=2, linestyle="--", label="Sampled original nonedge"),
    ], loc="outside lower center", ncols=3)
    fig.savefig(path, dpi=170)
    plt.close(fig)


UNMATCHED_CURVATURE_METHODS = ("Degree-only GCN", "Degree + curvature GCN",
                               "Negative degree sum")


def run_seed(train_complete, test_complete, seed, epochs, sanity_directory=None, *,
             curvature=False, curvature_only=False, shortest_path=False):
    training_rng = random.Random(seed)
    test_rng = random.Random(seed + 10_000)
    train = [Example(graph, training_rng, curvature=curvature) for graph in train_complete]
    test = []
    test_paths = []
    for index, graph in enumerate(test_complete):
        if sanity_directory is not None and index in (0, 30, 70):
            state = test_rng.getstate()
            visible, labels = mask_edges(graph, test_rng, recompute_curvature=False)
            test_rng.setstate(state)
            plot_example(visible, labels, sanity_directory / f"test_{index + 1:03d}.png",
                         f"Test graph {index + 1} · mask run {seed}")
        masked = None
        if shortest_path:
            masked = mask_edges(graph, test_rng, recompute_curvature=False)
            test_paths.append(np.asarray(path_scores(*masked)))
        test.append(Example(graph, test_rng, score_neighbors=not curvature,
                            masked=masked, curvature=curvature))

    # Fix initialization and shuffling across runs to isolate mask variation.
    rng = np.random.default_rng(SEED)
    models = [GCN(rng)]
    if curvature:
        models.append(GCN(np.random.default_rng(SEED), curvature=True))
    if curvature_only:
        for example in (*train, *test):
            example.mean_curvature_features = example.curvature_features[:, 1:2].copy()
        model = GCN(np.random.default_rng(SEED))
        model.feature_attribute = "mean_curvature_features"
        models.append(model)
    for _ in range(epochs):
        for index in rng.permutation(len(train)):
            for candidate in models:
                candidate.train_step(train[index])

    methods = UNMATCHED_CURVATURE_METHODS if curvature else METHODS
    if curvature_only:
        methods = (*methods[:2], "Mean curvature-only GCN", *methods[2:])
    if shortest_path:
        methods += (SHORTEST_PATH,)
    pooled = defaultdict(lambda: tuple([] for _ in range(len(methods) + 1)))
    for index, graph in enumerate(test):
        scores = [candidate.forward(graph)[0] for candidate in models]
        if not curvature:
            scores.append(graph.common)
        degree_scores = -(graph.degree[graph.left, 0] + graph.degree[graph.right, 0])
        scores.append(degree_scores)
        if shortest_path:
            scores.append(test_paths[index])
        for region, selection in graph.groups.items():
            for destination, values in zip(pooled[region], (graph.targets, *scores)):
                destination.extend(values[selection])
    results = {}
    for region, (targets, *scores_by_method) in pooled.items():
        for method, scores in zip(methods, scores_by_method):
            results[region, method] = ranking_metrics(np.asarray(targets), np.asarray(scores))
    return results


def write_results(directory, runs, epochs, train_count, test_count, *, curvature=False,
                  curvature_only=False, shortest_path=False):
    methods = UNMATCHED_CURVATURE_METHODS if curvature else METHODS
    if curvature_only:
        methods = (*methods[:2], "Mean curvature-only GCN", *methods[2:])
    if shortest_path:
        methods += (SHORTEST_PATH,)
    directory.mkdir(parents=True, exist_ok=True)
    fields = ["region", "method", "roc_auc", "average_precision"]
    with (directory / "per_seed.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["mask_seed", "train_mask_seed", "test_mask_seed", *fields])
        for seed, run in zip(MASK_SEEDS, runs):
            for (region, method), (auc, ap) in run.items():
                writer.writerow([seed, seed, seed + 10_000, region, method, auc, ap])
    lines = [
        "# Unmatched link prediction with curvature" if curvature else "# CPU link-prediction baseline", "",
        f"{train_count} training graphs, {test_count} test graphs, and {epochs} fixed Adam epochs per run. "
        "Test predictions are pooled by region within each run, then metrics are averaged across runs. "
        "The validation split is unused. Model initialization and training-order seeds stay fixed.", "",
        "Negative degree sum scores each candidate as the negative sum of its two endpoint "
        "degrees in the visible graph. All methods score the same test pairs.", "",
    ]
    if shortest_path:
        lines.extend(["Shortest path ranks pairs by the negative unweighted hop distance "
                      "on the visible graph.", ""])
    if curvature:
        lines.extend([
            "The degree-only and degree + curvature GCNs use visible degree and identical unmatched training pairs. "
            "The curvature model also uses mean incident half-idle Ollivier–Ricci curvature "
            "on the visible graph, including bridges.", "",
        ])
    if curvature_only:
        lines.extend([
            "The curvature-only GCN takes mean incident half-idle Ollivier–Ricci curvature "
            "as its sole node input. It shares the original graph normalization, masks, "
            "unmatched pairs, initialization scheme, and training order.", "",
        ])
    lines.extend([
        "[Per-seed scores](per_seed.csv) · [Aggregate scores](aggregate.csv)", "",
        "| Region | Method | Mean ROC-AUC | Mean average precision |",
        "|---|---|---:|---:|",
    ])
    with (directory / "aggregate.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["region", "method", "mean_roc_auc", "mean_average_precision", "seed_count"])
        for region in REGIONS:
            for method in methods:
                auc, ap = np.mean([run[region, method] for run in runs], axis=0)
                writer.writerow([region, method, auc, ap, len(runs)])
                lines.append(f"| {region} | {method} | {auc:.4f} | {ap:.4f} |")
    if not curvature:
        lines.extend([
            "", "## Sanity plots", "",
            "The panels show the exact region-local pairs scored in test mask run 1729. "
            "Red solid lines mark masked original edges, and orange dashed lines mark "
            "sampled original nonedges. Gray lines show visible regional edges. "
            "The bridges are visible to the models and run between the plotted panels.", "",
        ])
        lines.extend(f"- [Test graph {index}](sanity/test_{index:03d}.png)" for index in (1, 31, 71))
    (directory / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return lines


def match_pairs(complete, visible, labels, rng):
    """Match within each degree bucket without reusing a negative."""
    degrees = dict(visible.degree)

    def signature(u, v):
        return tuple(sorted((degrees[u], degrees[v])))

    matched = {}
    for region, label in labels.items():
        positives = defaultdict(list)
        for edge in label["positives"]:
            positives[signature(*edge)].append(edge)
        nodes = sorted(n for n, data in complete.nodes(data=True)
                       if data["region"] == region and data["interior"])
        negatives = defaultdict(list)
        for index, u in enumerate(nodes):
            for v in nodes[index + 1:]:
                key = signature(u, v)
                if key in positives and not complete.has_edge(u, v):
                    negatives[key].append((u, v))
        selected_positive, selected_negative = [], []
        for key, edges in positives.items():
            count = min(len(edges), len(negatives[key]))
            selected_positive.extend(rng.sample(edges, count))
            selected_negative.extend(rng.sample(negatives[key], count))
        matched[region] = dict(positives=selected_positive, negatives=selected_negative)
    return matched


SHORTEST_PATH = "Negative shortest-path distance"
MATCHED_METHODS = ("Degree-only GCN", "Degree + curvature GCN", "Negative degree sum",
                   SHORTEST_PATH)
CURVATURE_STD_METHODS = ("Degree + mean curvature GCN", "Degree + mean curvature + SD GCN")


def matched_examples(graphs, seed, split):
    offset = {"train": 0, "validation": 20_000, "test": 10_000}[split]
    mask_rng = random.Random(seed + offset)
    match_rng = random.Random(f"{seed}:{split}:degree-matched")
    for graph in graphs:
        visible, labels = mask_edges(graph, mask_rng, recompute_curvature=False)
        yield graph, visible, labels, match_pairs(graph, visible, labels, match_rng)


def path_scores(visible, labels):
    return [-nx.shortest_path_length(visible, u, v)
            for label in labels.values()
            for u, v in label["positives"] + label["negatives"]]


def validation_auc(model, validation, regions=REGIONS):
    pooled = {region: ([], []) for region in regions}
    for graph in validation:
        scores = model.forward(graph)[0]
        for region, (targets, logits) in pooled.items():
            selection = graph.groups[region]
            targets.extend(graph.targets[selection])
            logits.extend(scores[selection])
    aucs = []
    for region, (targets, logits) in pooled.items():
        if len(set(targets)) != 2:
            raise ValueError(f"Validation is missing a class in {region}")
        aucs.append(ranking_metrics(np.asarray(targets), np.asarray(logits))[0])
    return aucs


def run_matched(train_complete, validation_complete, test_complete, seed, epochs, *,
                curvature_std=False, mixed_model=None, on_selected=None):
    methods = matched_methods(curvature_std, mixed_model is not None)
    matching = []
    datasets = []
    test_paths = []
    for split, graphs in (("train", train_complete), ("validation", validation_complete),
                          ("test", test_complete)):
        counts = {region: [0, 0] for region in REGIONS}
        dataset = []
        for graph, visible, labels, matched in matched_examples(graphs, seed, split):
            for region, label in matched.items():
                counts[region][0] += len(labels[region]["positives"])
                counts[region][1] += len(label["positives"])
            if any(label["positives"] for label in matched.values()):
                dataset.append(Example(graph, None, masked=(visible, matched),
                                       curvature=mixed_model is None, curvature_std=curvature_std))
                if split == "test" and not curvature_std:
                    test_paths.append(np.asarray(path_scores(visible, matched)))
        datasets.append(dataset)
        matching.extend((seed, split, region, total, kept)
                        for region, (total, kept) in counts.items())
    train, validation, test = datasets
    models = [
        GCN(np.random.default_rng(SEED), curvature=curvature_std),
        (GCN(np.random.default_rng(SEED), curvature=True, curvature_std=curvature_std)
         if mixed_model is None else mixed_model(np.random.default_rng(SEED))),
    ]
    order = np.random.default_rng(SEED)
    best_auc = [-np.inf] * len(models)
    best_parameters = [None] * len(models)
    best_epochs = [None] * len(models)
    history = []
    for epoch in range(1, epochs + 1):
        for index in order.permutation(len(train)):
            for model in models:
                model.train_step(train[index])
        for index, model in enumerate(models):
            aucs = validation_auc(model, validation)
            mean_auc = float(np.mean(aucs))
            history.append((seed, methods[index], epoch, *aucs, mean_auc))
            if mean_auc > best_auc[index]:
                best_auc[index] = mean_auc
                best_epochs[index] = epoch
                best_parameters[index] = [parameter.copy() for parameter in model.parameters]
    for model, parameters in zip(models, best_parameters):
        model.parameters = parameters
    if on_selected is not None:
        on_selected(dict(zip(methods, zip(models, best_epochs))))
    pooled = {region: tuple([] for _ in range(len(methods) + 1)) for region in REGIONS}
    for index, graph in enumerate(test):
        scores = [model.forward(graph)[0] for model in models]
        if not curvature_std:
            scores.append(-(graph.degree[graph.left, 0] + graph.degree[graph.right, 0]))
            scores.append(test_paths[index])
        for region, selection in graph.groups.items():
            for destination, values in zip(pooled[region], (graph.targets, *scores)):
                destination.extend(values[selection])
    results = {}
    for region, (targets, *scores_by_method) in pooled.items():
        for method, scores in zip(methods, scores_by_method):
            results[region, method] = (ranking_metrics(np.asarray(targets), np.asarray(scores))
                                       if targets else (float("nan"), float("nan")))
        if targets and not curvature_std:
            assert np.allclose(results[region, "Negative degree sum"], (0.5, 0.5))
    selected = {(seed, method): epoch
                for method, epoch in zip(methods, best_epochs)}
    return results, matching, history, selected


MIXED_METHOD = "Equal-weight mixed-curvature GCN"


def matched_methods(curvature_std, mixed):
    if mixed:
        return (MATCHED_METHODS[0], MIXED_METHOD, *MATCHED_METHODS[2:])
    return CURVATURE_STD_METHODS if curvature_std else MATCHED_METHODS


def write_matched(directory, runs, counts, epochs, *, history=None, selected=None,
                  curvature_std=False, split_sizes=(480, 80, 80), previously_evaluated=True, mixed=False):
    methods = matched_methods(curvature_std, mixed)
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / "matching.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["mask_seed", "split", "region", "masked_positives", "matched_positives"])
        writer.writerows(counts)
    with (directory / "per_seed.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["mask_seed", "region", "method", "roc_auc", "average_precision"])
        for seed, run in zip(MASK_SEEDS, runs):
            writer.writerows((seed, region, method, *metrics)
                             for (region, method), metrics in run.items())
    training = f"Both GCNs use the same matched pairs, fixed initialization and training order, and {epochs} Adam epochs."
    if history is not None:
        training += (
            " Each GCN separately selects the epoch with highest mean validation ROC-AUC "
            "across the three regions, weighting regions equally and preferring the earliest "
            "epoch on ties. Validation pairs are shared across models and fixed across epochs."
        )
    lines = [
        "# Degree-matched GCN ablation for curvature SD" if curvature_std
        else "# Degree-matched link prediction", "",
        "Original masks are replayed for all five seeds. Within each graph and region, sample "
        "original nonedges without replacement by unordered visible endpoint degree pair. "
        "Unmatched positives stay masked and are omitted from the labels and metrics.", "",
        training, "",
    ]
    if mixed:
        lines.extend([
            "The mixed encoder uses the same degree input and Euclidean message passing. "
            "Three equal-dimensional heads map into unit hyperbolic, Euclidean and spherical "
            "spaces. The decoder uses equal weights on negative squared geodesic distances "
            "and learns a shared intercept. The spherical coordinates are scaled by one half "
            "before projection to match the other heads' local distance scale at the origin.", "",
        ])
    else:
        lines.extend([
            "The degree-plus-curvature baseline adds mean incident half-idle Ollivier–Ricci "
            "curvature computed on the masked graph, including visible bridges.", "",
        ])
    if curvature_std:
        lines.extend([
            "Both models use degree and mean curvature. The ablation adds the population "
            "standard deviation of each node’s visible incident edge curvatures, including "
            "bridges, with a zero-initialized input weight.", "",
        ])
    else:
        lines.extend([
            "The shortest-path baseline scores each pair by the negative unweighted hop distance "
            "in the same masked graph.", "",
        ])
    lines.extend([
        "## Coverage across all five runs", "",
        "| Split | Region | Matched | Masked | Coverage |", "|---|---|---:|---:|---:|",
    ])
    for split in dict.fromkeys(row[1] for row in counts):
        for region in REGIONS:
            available, kept = np.sum([(total, matched) for _, part, regime, total, matched in counts
                                      if part == split and regime == region], axis=0)
            lines.append(f"| {split} | {region} | {kept:,} | {available:,} | {kept / available:.1%} |")
    lines.extend(["", "## Test metrics", ""])
    if history is not None:
        train_size, validation_size, test_size = split_sizes
        if previously_evaluated:
            lines.append(f"This is a follow-up on the previously evaluated {test_size}-graph test split.")
        lines.extend([
            f"The run uses {train_size} training graphs, {validation_size} validation graphs "
            f"for checkpoint selection, and {test_size} test graphs.", "",
        ])
    lines.extend([
                  "Predictions are pooled by region within each run. The mean uses runs with "
                  "at least one matched pair in that region.", "",
                  "| Region | Method | Mean ROC-AUC | Mean AP | Seeds |", "|---|---|---:|---:|---:|"])
    with (directory / "aggregate.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["region", "method", "mean_roc_auc", "mean_average_precision", "seed_count"])
        for region in REGIONS:
            for method in methods:
                valid = [run[region, method] for run in runs if np.isfinite(run[region, method][0])]
                auc, ap = np.mean(valid, axis=0) if valid else (float("nan"), float("nan"))
                writer.writerow([region, method, auc, ap, len(valid)])
                lines.append(f"| {region} | {method} | {auc:.4f} | {ap:.4f} | {len(valid)} |")
    if history is not None:
        paired_changes = {region: [] for region in REGIONS}
        with (directory / "validation_epochs.csv").open("w", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(["mask_seed", "method", "epoch", "spherical_roc_auc",
                             "euclidean_roc_auc", "hyperbolic_roc_auc", "mean_roc_auc", "selected"])
            writer.writerows((*row, row[2] == selected[row[:2]]) for row in history)
        with (directory / "paired_changes.csv").open("w", newline="") as stream:
            writer = csv.writer(stream)
            epoch_fields = (["mean_curvature_epoch", "curvature_std_epoch"] if curvature_std
                            else ["degree_only_epoch", "mixed_encoder_epoch" if mixed else "curvature_epoch"])
            writer.writerow(["mask_seed", "region", *epoch_fields,
                             "delta_roc_auc", "delta_average_precision"])
            for seed, run in zip(MASK_SEEDS, runs):
                for region in REGIONS:
                    baseline, curvature = methods[:2]
                    auc, ap = np.subtract(run[region, curvature], run[region, baseline])
                    paired_changes[region].append((auc, ap))
                    writer.writerow([seed, region, selected[seed, baseline],
                                     selected[seed, curvature], auc, ap])
        if curvature_std:
            lines.extend(["", "## Paired test changes from adding SD", "",
                          "| Region | Mean Δ AUC | Mean Δ AP | Seeds with higher AUC |",
                          "|---|---:|---:|---:|"])
            for region, changes in paired_changes.items():
                auc, ap = np.mean(changes, axis=0)
                wins = sum(change[0] > 0 for change in changes)
                lines.append(f"| {region} | {auc:+.4f} | {ap:+.4f} | {wins}/{len(changes)} |")
        lines.extend(["", "[Validation scores and selected epochs](validation_epochs.csv) · "
                      "[Paired test changes](paired_changes.csv)"])
    lines.extend(["", "[Per-seed metrics](per_seed.csv) · [Aggregate metrics](aggregate.csv) · "
                  "[Match counts by seed](matching.csv)", ""])
    (directory / "README.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


def add_shortest_path(directory, test):
    """Extend existing matched metrics without retraining either GCN."""
    with (directory / "matching.csv").open() as stream:
        counts = [(int(r["mask_seed"]), r["split"], r["region"],
                   int(r["masked_positives"]), int(r["matched_positives"]))
                  for r in csv.DictReader(stream)]
    with (directory / "per_seed.csv").open() as stream:
        runs = {seed: {} for seed in MASK_SEEDS}
        for row in csv.DictReader(stream):
            runs[int(row["mask_seed"])][row["region"], row["method"]] = (
                float(row["roc_auc"]), float(row["average_precision"])
            )
    report = (directory / "README.md").read_text(encoding="utf-8")
    epochs = int(report.split(" Adam epochs.", 1)[0].rsplit(maxsplit=1)[-1])
    expected = {(seed, region): (total, kept)
                for seed, split, region, total, kept in counts if split == "test"}
    for seed, run in runs.items():
        pooled = {region: ([], []) for region in REGIONS}
        masked_counts = dict.fromkeys(REGIONS, 0)
        for _, visible, labels, matched in matched_examples(test, seed, "test"):
            for region, label in matched.items():
                targets, scores = pooled[region]
                masked_counts[region] += len(labels[region]["positives"])
                targets.extend([1] * len(label["positives"]) + [0] * len(label["negatives"]))
                scores.extend(path_scores(visible, {region: label}))
        for region, (targets, scores) in pooled.items():
            if (masked_counts[region], sum(targets)) != expected[seed, region]:
                raise ValueError(f"Replayed coverage differs for seed {seed}, {region}")
            run[region, SHORTEST_PATH] = (ranking_metrics(np.asarray(targets), np.asarray(scores))
                                          if targets else (float("nan"), float("nan")))
    write_matched(directory, list(runs.values()), counts, epochs)


LOGISTIC_MODELS = ("Distance only", "Distance + curvature", SHORTEST_PATH)


def logistic_pairs(graphs, seed, split):
    features, targets, groups = [], [], []
    for _, visible, _, matched in matched_examples(graphs, seed, split):
        endpoints = {node for label in matched.values()
                     for key in ("positives", "negatives") for edge in label[key] for node in edge}
        if not endpoints:
            continue
        incident_edges = {tuple(sorted((u, v))) for u in endpoints for v in visible[u]}
        sources = {node for edge in incident_edges for node in edge}
        sources.update(neighbor for node in tuple(sources) for neighbor in visible[node])
        distances = {node: nx.single_source_shortest_path_length(visible, node, cutoff=3)
                     for node in sources}
        curvature = dict.fromkeys(endpoints, 0.0)
        for u, v in sorted(incident_edges):
            value = ollivier_curvature(visible, u, v, distances)
            if u in endpoints:
                curvature[u] += value
            if v in endpoints:
                curvature[v] += value
        for node in endpoints:
            curvature[node] /= visible.degree[node]
        for region, labels in matched.items():
            pairs = labels["positives"] + labels["negatives"]
            for u, v in pairs:
                left, right = curvature[u], curvature[v]
                features.append((nx.shortest_path_length(visible, u, v),
                                 (left + right) / 2, abs(left - right)))
            targets.extend([1] * len(labels["positives"]) + [0] * len(labels["negatives"]))
            groups.extend([region] * len(pairs))
    return np.asarray(features), np.asarray(targets), np.asarray(groups)


def logistic_scores(train, targets, test):
    """Fit a logistic model with a small L2 penalty and return test logits."""
    center, scale = train.mean(axis=0), train.std(axis=0)
    scale[scale == 0] = 1
    design = np.column_stack((np.ones(len(train)), (train - center) / scale))
    coefficients = np.zeros(design.shape[1])
    penalty = np.diag([0.0] + [1e-4] * train.shape[1])

    def loss(weights):
        logits = design @ weights
        return np.mean(np.logaddexp(0, logits) - targets * logits) + weights @ penalty @ weights / 2

    for _ in range(100):
        logits = design @ coefficients
        probability = np.exp(-np.logaddexp(0, -logits))
        gradient = design.T @ (probability - targets) / len(train) + penalty @ coefficients
        if np.max(np.abs(gradient)) < 1e-9:
            break
        variance = probability * (1 - probability)
        hessian = (design.T * variance) @ design / len(train) + penalty
        step = np.linalg.solve(hessian, gradient)
        current = loss(coefficients)
        fraction = 1.0
        while loss(coefficients - fraction * step) > current:
            fraction *= 0.5
            if fraction < 1e-12:
                raise RuntimeError("Logistic regression line search stalled")
        coefficients -= fraction * step
    else:
        raise RuntimeError("Logistic regression did not converge")
    return coefficients[0] + ((test - center) / scale) @ coefficients[1:]


def run_logistic(directory, train_graphs, test_graphs):
    with (directory / "per_seed.csv").open() as stream:
        benchmark = {(int(r["mask_seed"]), r["region"]):
                     (float(r["roc_auc"]), float(r["average_precision"]))
                     for r in csv.DictReader(stream) if r["method"] == SHORTEST_PATH}
    with (directory / "matching.csv").open() as stream:
        expected = {(int(r["mask_seed"]), r["split"], r["region"]): int(r["matched_positives"])
                    for r in csv.DictReader(stream)}
    runs = {}
    hop_rows = []
    for seed in MASK_SEEDS:
        train, labels, train_groups = logistic_pairs(train_graphs, seed, "train")
        test, targets, groups = logistic_pairs(test_graphs, seed, "test")
        scores = (logistic_scores(train[:, :1], labels, test[:, :1]),
                  logistic_scores(train, labels, test), -test[:, 0])
        for region in REGIONS:
            selected = groups == region
            assert sum(labels[train_groups == region]) == expected[seed, "train", region]
            assert sum(targets[selected]) == expected[seed, "test", region]
            for method, values in zip(LOGISTIC_MODELS, scores):
                runs[seed, region, method] = ranking_metrics(targets[selected], values[selected])
            assert np.allclose(runs[seed, region, SHORTEST_PATH], benchmark[seed, region])
            for hops in np.unique(test[selected, 0]):
                group = selected & (test[:, 0] == hops)
                labels_at_hop = targets[group]
                positives = int(labels_at_hop.sum())
                negatives = len(labels_at_hop) - positives
                if positives and negatives:
                    auc, _ = ranking_metrics(labels_at_hop, scores[1][group])
                    hop_rows.append((seed, region, int(hops), positives, negatives,
                                     0.5, auc, auc - 0.5))
                else:
                    hop_rows.append((seed, region, int(hops), positives, negatives,
                                     None, None, None))
        print(f"Completed logistic comparison for mask seed {seed}", flush=True)
    output = directory / "logistic"
    output.mkdir(exist_ok=True)
    with (output / "hop_stratified.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["mask_seed", "region", "hops", "positives", "negatives",
                         "distance_only_roc_auc", "distance_curvature_roc_auc", "delta_roc_auc"])
        writer.writerows(hop_rows)
    with (output / "per_seed.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["mask_seed", "region", "method", "roc_auc", "average_precision"])
        writer.writerows((*key, *value) for key, value in runs.items())
    lines = [
        "# Does curvature improve on hop distance?", "",
        "This analysis follows up on the previously evaluated 80-graph test split.", "",
        "For each of the five mask seeds, fit each model once on the pooled degree-matched "
        "training pairs and score the same held-out pairs. Feature standardization uses "
        "training statistics. Logistic regression uses an L2 penalty of 0.0001 on slopes. "
        "Curvature is the mean incident half-idle Ollivier–Ricci curvature of each endpoint "
        "on the masked graph, including the visible bridges.", "",
        "| Region | Method | Mean ROC-AUC | Mean AP |",
        "|---|---|---:|---:|",
    ]
    deltas = []
    with (output / "aggregate.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["region", "method", "mean_roc_auc", "mean_average_precision"])
        for region in REGIONS:
            by_method = {method: np.array([runs[seed, region, method] for seed in MASK_SEEDS])
                         for method in LOGISTIC_MODELS}
            for method, metrics in by_method.items():
                auc, ap = metrics.mean(axis=0)
                writer.writerow([region, method, auc, ap])
                lines.append(f"| {region} | {method} | {auc:.4f} | {ap:.4f} |")
            changes = by_method[LOGISTIC_MODELS[1]] - by_method[LOGISTIC_MODELS[0]]
            deltas.extend((seed, region, *change) for seed, change in zip(MASK_SEEDS, changes))
    with (output / "paired_changes.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["mask_seed", "region", "delta_roc_auc", "delta_average_precision"])
        writer.writerows(deltas)
    lines.extend(["", "## Paired change from adding curvature", "",
                  "| Region | Mean Δ AUC | Mean Δ AP | Seeds with higher AUC |",
                  "|---|---:|---:|---:|"])
    for region in REGIONS:
        values = np.array([(auc, ap) for _, name, auc, ap in deltas if name == region])
        auc, ap = values.mean(axis=0)
        lines.append(f"| {region} | {auc:+.4f} | {ap:+.4f} | {sum(values[:, 0] > 0)}/5 |")
    lines.extend(["", "The raw negative hop distance matched the previously saved baseline for "
                  "every region and seed.", "",
                  "Within each exact hop distance, distance-only scores tie and have ROC-AUC "
                  "0.5 when both classes are present. The stratified report uses the same "
                  "fitted distance-plus-curvature model and leaves AUC blank for single-class "
                  "groups.", "",
                  "[Hop-stratified test scores and counts](hop_stratified.csv)", "",
                  "[Per-seed scores](per_seed.csv) · [Aggregate scores](aggregate.csv) · "
                  "[Paired changes](paired_changes.csv)", ""])
    (output / "README.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=5,
                        help="Adam epochs per seed (default: 5)")
    layouts = parser.add_mutually_exclusive_group()
    layouts.add_argument("--varying-center", action="store_true",
                        help="Run on the balanced two-bridge dataset with rotating centers")
    layouts.add_argument("--simple-triangle", action="store_true",
                         help="Run on the triangle dataset with a bridge between each region pair")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--degree-matched", action="store_true",
                        help="Compare GCNs on matched pairs after validation checkpoint selection")
    modes.add_argument("--curvature-std-ablation", action="store_true",
                        help="Add incident curvature SD to a degree-plus-mean-curvature GCN")
    modes.add_argument("--unmatched-curvature", action="store_true",
                        help="Compare degree-only and degree-plus-curvature on original unmatched pairs")
    modes.add_argument("--unmatched-curvature-only", action="store_true",
                        help="Add a mean-curvature-only GCN to the unmatched comparison")
    modes.add_argument("--shortest-path-only", action="store_true",
                        help="Append shortest-path scores to existing matched results")
    modes.add_argument("--logistic", action="store_true",
                        help="Compare logistic models overall and by exact hop on matched pairs")
    args = parser.parse_args(argv)
    if args.epochs < 1:
        parser.error("--epochs must be positive")

    dataset = HERE
    if args.varying_center:
        dataset = VARYING_CENTER_DATASET
    elif args.simple_triangle:
        dataset = HERE / SIMPLE_TRIANGLE
    directory = TWO_BRIDGE_RESULTS if dataset == HERE else dataset / "link_prediction"
    if dataset != HERE and args.shortest_path_only:
        parser.error("This dataset's degree-matched run already scores shortest path")
    if args.shortest_path_only:
        add_shortest_path(directory / "degree_matched", list(load_graphs("test")))
        return
    train, test = (list(load_graphs(split, dataset=dataset)) for split in ("train", "test"))
    if not train or not test:
        parser.error("The saved training and test splits must be nonempty")
    if args.logistic:
        matched = directory / "degree_matched"
        run_logistic(matched if dataset == HERE else matched / "validation_selected", train, test)
        return
    if args.degree_matched or args.curvature_std_ablation:
        validation = list(load_graphs("validation", dataset=dataset))
        if not validation:
            parser.error("The saved validation split must be nonempty")
        runs, counts, history, selected = [], [], [], {}
        for seed in MASK_SEEDS:
            results, coverage, epoch_scores, best = run_matched(
                train, validation, test, seed, args.epochs,
                curvature_std=args.curvature_std_ablation,
            )
            runs.append(results)
            counts.extend(coverage)
            history.extend(epoch_scores)
            selected.update(best)
            print(f"Completed degree-matched mask seed {seed}", flush=True)
        matched_directory = directory / "degree_matched"
        output = (matched_directory / "ablation" / "curvature_std" if args.curvature_std_ablation
                  else matched_directory / "validation_selected")
        write_matched(output, runs, counts, args.epochs, history=history, selected=selected,
                      curvature_std=args.curvature_std_ablation,
                      split_sizes=(len(train), len(validation), len(test)),
                      previously_evaluated=dataset == HERE)
        return
    curvature = args.unmatched_curvature or args.unmatched_curvature_only
    sanity = None if curvature else directory / "sanity"
    if sanity is not None:
        sanity.mkdir(parents=True, exist_ok=True)
    if args.unmatched_curvature_only:
        directory = directory / "unmatched_curvature_only"
    elif args.unmatched_curvature:
        directory = directory / "unmatched_curvature"
    runs = []
    for seed in MASK_SEEDS:
        runs.append(run_seed(train, test, seed, args.epochs,
                             sanity_directory=sanity if seed == MASK_SEEDS[0] else None,
                             curvature=curvature,
                             curvature_only=args.unmatched_curvature_only,
                             shortest_path=args.simple_triangle))
        print(f"Completed mask seed {seed}", flush=True)
    print("\n".join(write_results(directory, runs, args.epochs, len(train), len(test),
                                  curvature=curvature,
                                  curvature_only=args.unmatched_curvature_only,
                                  shortest_path=args.simple_triangle)))


if __name__ == "__main__":
    main()
