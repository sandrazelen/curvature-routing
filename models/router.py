"""Train an Ollivier–Ricci router and optionally fine-tune its encoder."""

import argparse
import csv
import hashlib
import json
from tempfile import NamedTemporaryFile
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np

from .link_prediction import (
    AdamModel, HERE, MASK_SEEDS, MIXED_METHOD, REGIONS, SEED, TWO_BRIDGE_RESULTS,
    VARYING_CENTER_DATASET,
    Example, load_graphs, matched_examples, ranking_metrics, validation_auc,
)
from .mixed_curvature import MixedCurvatureGCN
from data.generate import SIMPLE_TRIANGLE

TRIANGLE = HERE / SIMPLE_TRIANGLE
LAYOUTS = {
    "spherical-center": (HERE, TWO_BRIDGE_RESULTS),
    "rotating-center": (VARYING_CENTER_DATASET, VARYING_CENTER_DATASET / "link_prediction"),
    "triangle": (TRIANGLE, TRIANGLE / "link_prediction"),
}
CURVATURE_CACHE_VERSION = "half-idle-ollivier-ricci-incident-mean-population-sd-v1"
ROUTER_EPOCHS = 5
GEOMETRIES = ("hyperbolic", "euclidean", "spherical")
FINETUNE_EPOCHS = 5
ENCODER_RATE = 1e-4


class CurvatureRouter(AdamModel):
    def __init__(self, rng):
        self.parameters = [rng.uniform(-0.5, 0.5, (2, 8)), np.zeros(8),
                           np.zeros((8, 3)), np.zeros(3)]
        self.first_moment = [np.zeros_like(parameter) for parameter in self.parameters]
        self.second_moment = [np.zeros_like(parameter) for parameter in self.parameters]
        self.step = 0

    def node_weights(self, graph):
        first, bias, second, output_bias = self.parameters
        hidden = np.tanh(graph.router_inputs @ first + bias)
        logits = hidden @ second + output_bias
        weights = np.exp(logits - logits.max(axis=1, keepdims=True))
        return weights / weights.sum(axis=1, keepdims=True), hidden

    def forward(self, graph):
        weights, hidden = self.node_weights(graph)
        # Express updates relative to uniform weighting to preserve exact baseline
        # scores, including ties, when the router is initialized.
        pair_weights = (weights[graph.left] + weights[graph.right]) / 2
        correction = np.sum((pair_weights - 1 / 3) * graph.distances, axis=1)
        return graph.equal_scores - correction, weights, hidden

    def train_step(self, graph):
        scores, weights, hidden = self.forward(graph)
        probability = 1 / (1 + np.exp(-np.clip(scores, -60, 60)))
        self.update_from_distances(graph, weights, hidden, graph.targets - probability,
                                   graph.distances)

    def update_from_distances(self, graph, weights, hidden, residual, distances):
        pair_gradient = residual[:, None] * distances / (2 * len(residual))
        weight_gradient = np.zeros_like(weights)
        np.add.at(weight_gradient, graph.left, pair_gradient)
        np.add.at(weight_gradient, graph.right, pair_gradient)
        logit_gradient = weights * (
            weight_gradient - np.sum(weights * weight_gradient, axis=1, keepdims=True)
        )
        hidden_gradient = (logit_gradient @ self.parameters[2].T) * (1 - hidden**2)
        self.update_parameters((
            graph.router_inputs.T @ hidden_gradient, hidden_gradient.sum(axis=0),
            hidden.T @ logit_gradient, logit_gradient.sum(axis=0),
        ))


class JointRouter:
    def __init__(self, encoder, router):
        self.encoder = encoder
        self.router = router

    @property
    def parameters(self):
        return self.encoder.parameters + self.router.parameters

    @parameters.setter
    def parameters(self, values):
        count = len(self.encoder.parameters)
        self.encoder.parameters = values[:count]
        self.router.parameters = values[count:]

    def forward(self, graph):
        distances, *state = self.encoder.pair_distances(graph)
        weights, hidden = self.router.node_weights(graph)
        pair_weights = (weights[graph.left] + weights[graph.right]) / 2
        equal = self.encoder.parameters[-1] - distances.mean(axis=1)
        scores = equal - np.sum((pair_weights - 1 / 3) * distances, axis=1)
        return scores, weights, hidden, pair_weights, distances, state

    def train_step(self, graph):
        scores, weights, hidden, pair_weights, distances, state = self.forward(graph)
        probability = 1 / (1 + np.exp(-np.clip(scores, -60, 60)))
        residual = (probability - graph.targets) / len(scores)
        self.encoder.update_from_distances(
            graph, state, residual, -residual[:, None] * pair_weights, ENCODER_RATE
        )
        self.router.update_from_distances(graph, weights, hidden, graph.targets - probability,
                                          distances)



class GlobalRouter(AdamModel):
    """Learn a softmax over three weights shared by every node and pair."""

    def __init__(self):
        self.parameters = [np.zeros(3)]
        self.first_moment = [np.zeros(3)]
        self.second_moment = [np.zeros(3)]
        self.step = 0

    def forward(self, graph):
        logits, = self.parameters
        weights = np.exp(logits - logits.max())
        weights /= weights.sum()
        correction = np.sum((weights - 1 / 3) * graph.distances, axis=1)
        return graph.equal_scores - correction, np.broadcast_to(weights, (len(graph.degree), 3))

    def train_step(self, graph):
        scores, node_weights = self.forward(graph)
        weights = node_weights[0]
        probability = 1 / (1 + np.exp(-np.clip(scores, -60, 60)))
        gradient = (graph.targets - probability) @ graph.distances / len(scores)
        self.update_parameters((weights * (gradient - weights @ gradient),))



def read_rows(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def write_rows(path, columns, rows):
    with path.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(columns)
        writer.writerows(rows)


def visible_key(graph):
    # Node order determines how the cached rows line up with the encoder inputs.
    edges = sorted(tuple(sorted(edge)) for edge in graph.edges)
    payload = json.dumps((CURVATURE_CACHE_VERSION, list(graph), edges), separators=(",", ":"))
    return hashlib.sha256(payload.encode()).hexdigest()


def save_cache(path, features):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, suffix=".npz", delete=False) as temporary:
        np.savez_compressed(temporary, **features)
    Path(temporary.name).replace(path)


def run_seed(task, *, finetune=False, on_test_scores=None):
    layout, seed, global_only = task
    dataset_root, results_root = LAYOUTS[layout]
    matched_root = results_root / "degree_matched"
    baseline = matched_root / "equal_weight_mixed"
    datasets = {}
    coverage = []
    for split in ("train", "validation", "test"):
        dataset = []
        counts = {region: [0, 0] for region in REGIONS}
        cache_path = matched_root / "curvature_cache" / f"{seed}_{split}.npz"
        cached = {}
        if not global_only and cache_path.is_file():
            with np.load(cache_path) as archive:
                cached.update(archive)
        cache_misses = 0
        for graph, visible, labels, matched in matched_examples(
            load_graphs(split, dataset=dataset_root), seed, split
        ):
            for region, label in matched.items():
                counts[region][0] += len(labels[region]["positives"])
                counts[region][1] += len(label["positives"])
            if any(label["positives"] for label in matched.values()):
                if global_only:
                    example = Example(graph, None, masked=(visible, matched))
                else:
                    key = visible_key(visible)
                    compute_curvature = key not in cached
                    example = Example(graph, None, masked=(visible, matched),
                                      curvature_std=compute_curvature)
                    if compute_curvature:
                        cached[key] = example.incident_curvature
                        cache_misses += 1
                    example.incident_curvature = cached[key]
                example.node_regions = np.array([visible.nodes[node]["region"] for node in visible])
                dataset.append(example)
        if cache_misses:
            save_cache(cache_path, cached)
        if not global_only:
            print(f"{layout} seed {seed} {split}: {cache_misses} curvature cache misses "
                  f"across {len(dataset)} graphs", flush=True)
        datasets[split] = dataset
        coverage.extend((seed, split, region, *counts[region]) for region in REGIONS)

    expected = [row for row in read_rows(baseline / "matching.csv") if int(row["mask_seed"]) == seed]
    assert [tuple(map(str, row)) for row in coverage] == [tuple(row.values()) for row in expected]
    train, validation, test = (datasets[split] for split in ("train", "validation", "test"))
    checkpoint, = [row for row in read_rows(baseline / "validation_epochs.csv")
                   if int(row["mask_seed"]) == seed and row["method"] == MIXED_METHOD
                   and row["selected"] == "True"]
    mixed = MixedCurvatureGCN(np.random.default_rng(SEED))
    order = np.random.default_rng(SEED)
    for _ in range(int(checkpoint["epoch"])):
        for index in order.permutation(len(train)):
            mixed.train_step(train[index])
    np.testing.assert_array_equal(
        validation_auc(mixed, validation),
        [float(checkpoint[f"{region.lower()}_roc_auc"]) for region in REGIONS],
    )

    if not global_only:
        curvature = np.concatenate([graph.incident_curvature for graph in train])
        center, spread = curvature.mean(axis=0), curvature.std(axis=0)
    for graph in (*train, *validation, *test):
        if not global_only:
            graph.router_inputs = (graph.incident_curvature - center) / spread
        graph.distances = mixed.pair_distances(graph)[0]
        graph.equal_scores = mixed.parameters[-1] - np.mean(graph.distances, axis=1)
    router = GlobalRouter() if global_only else CurvatureRouter(np.random.default_rng(SEED))
    for graph in (*train, *validation, *test):
        np.testing.assert_array_equal(router.forward(graph)[0], graph.equal_scores)

    history = []
    best_epoch = 0
    best_auc = -np.inf
    order = np.random.default_rng(SEED)
    for epoch in range(ROUTER_EPOCHS + 1):
        if epoch:
            for index in order.permutation(len(train)):
                router.train_step(train[index])
        aucs = validation_auc(router, validation)
        mean_auc = float(np.mean(aucs))
        history.append((seed, epoch, *aucs, mean_auc))
        if mean_auc > best_auc:
            best_epoch, best_auc = epoch, mean_auc
            best_parameters = [parameter.copy() for parameter in router.parameters]
    router.parameters = best_parameters

    comparisons = {}
    alignments = []
    frozen = [router.forward(graph) for graph in test]
    for region in (*REGIONS, "Overall"):
        selections = [graph.groups[region] if region != "Overall" else slice(None) for graph in test]
        targets = np.concatenate([graph.targets[selection] for graph, selection in zip(test, selections)])
        equal = np.concatenate([graph.equal_scores[selection] for graph, selection in zip(test, selections)])
        routed = np.concatenate([result[0][selection] for result, selection in zip(frozen, selections)])
        comparisons[region] = (*ranking_metrics(targets, equal), *ranking_metrics(targets, routed))
        if region != "Overall":
            weights = np.concatenate([result[1][graph.node_regions == region]
                                      for graph, result in zip(test, frozen)])
            alignments.append((seed, region, len(weights), *weights.mean(axis=0)))

    for row in read_rows(baseline / "per_seed.csv"):
        if int(row["mask_seed"]) == seed and row["method"] == MIXED_METHOD:
            np.testing.assert_array_equal(comparisons[row["region"]][:2],
                                          [float(row["roc_auc"]), float(row["average_precision"])])
    if finetune:
        previous = matched_root / "frozen_router"
        frozen_rows = [row for row in read_rows(previous / "per_seed.csv")
                       if int(row["seed"]) == seed]
        for row in frozen_rows:
            np.testing.assert_array_equal(comparisons[row["region"]],
                                          [float(row[key]) for key in
                                           ("equal_roc_auc", "equal_ap", "routed_roc_auc", "routed_ap")])
            assert int(row["router_epoch"]) == best_epoch
        return finetune_seed(layout, seed, mixed, router, train, validation, test,
                             comparisons, frozen, on_test_scores=on_test_scores)

    print(f"{layout}: completed seed {seed}: encoder epoch {checkpoint['epoch']}, router epoch {best_epoch}",
          flush=True)
    return checkpoint["epoch"], best_epoch, history, comparisons, alignments


def fresh_start(model, parameters):
    model.parameters = [parameter.copy() for parameter in parameters]
    return model


def finetune_seed(layout, seed, mixed, router, train, validation, test, previous, frozen, *,
                  on_test_scores=None):
    equal = fresh_start(MixedCurvatureGCN(np.random.default_rng(SEED)), mixed.parameters)
    joint_encoder = fresh_start(MixedCurvatureGCN(np.random.default_rng(SEED)), mixed.parameters)
    joint_router = fresh_start(CurvatureRouter(np.random.default_rng(SEED)), router.parameters)
    joint = JointRouter(joint_encoder, joint_router)
    for graph, result in zip(test, frozen):
        np.testing.assert_array_equal(joint.forward(graph)[0], result[0])
        np.testing.assert_array_equal(equal.forward(graph)[0], graph.equal_scores)

    models = {"Continued equal weight": equal, "Joint fine-tuning": joint}
    best = {}
    history = []
    order = np.random.default_rng(SEED)
    for epoch in range(FINETUNE_EPOCHS + 1):
        if epoch:
            for index in order.permutation(len(train)):
                equal.train_step(train[index], learning_rate=ENCODER_RATE)
                joint.train_step(train[index])
        for name, model in models.items():
            aucs = validation_auc(model, validation)
            mean_auc = float(np.mean(aucs))
            history.append((seed, name, epoch, *aucs, mean_auc))
            if name not in best or mean_auc > best[name][0]:
                best[name] = mean_auc, epoch, [value.copy() for value in model.parameters]
    for name, model in models.items():
        model.parameters = best[name][2]

    equal_scores = [equal.forward(graph)[0] for graph in test]
    routed = [joint.forward(graph) for graph in test]
    test_rows, weights = [], []
    for region in (*REGIONS, "Overall"):
        selections = [graph.groups[region] if region != "Overall" else slice(None) for graph in test]
        targets = np.concatenate([graph.targets[idx] for graph, idx in zip(test, selections)])
        equal_test = np.concatenate([scores[idx] for scores, idx in zip(equal_scores, selections)])
        routed_test = np.concatenate([result[0][idx] for result, idx in zip(routed, selections)])
        test_rows.extend((seed, region, name, *metrics) for name, metrics in (
            ("Equal weight", previous[region][:2]),
            ("Frozen router", previous[region][2:]),
            ("Continued equal weight", ranking_metrics(targets, equal_test)),
            ("Joint fine-tuning", ranking_metrics(targets, routed_test)),
        ))
        if region != "Overall":
            region_weights = np.concatenate([result[1][graph.node_regions == region]
                                             for graph, result in zip(test, routed)])
            weights.append((seed, region, len(region_weights), *region_weights.mean(axis=0)))
    selected = {name: values[1] for name, values in best.items()}
    if on_test_scores is not None:
        on_test_scores(seed, test, {
            "Equal weight": [graph.equal_scores for graph in test],
            "Frozen router": [result[0] for result in frozen],
            "Continued equal weight": equal_scores,
            "Joint fine-tuning": [result[0] for result in routed],
        })
    print(f"{layout}: completed seed {seed}: selected continued epoch "
          f"{selected['Continued equal weight']}, joint epoch {selected['Joint fine-tuning']}",
          flush=True)
    return test_rows, history, selected, weights


def write_finetune_report(layout, results):
    output = LAYOUTS[layout][1] / "degree_matched" / "joint_finetuning"
    output.mkdir(parents=True, exist_ok=True)
    rows = [row for test_rows, _, _, _ in results for row in test_rows]
    write_rows(output / "per_seed.csv", ("seed", "region", "method", "roc_auc", "average_precision"),
               rows)
    write_rows(output / "validation_epochs.csv",
               ("seed", "method", "epoch", *REGIONS, "mean_roc_auc", "selected"),
               ((*row, row[2] == selected[row[1]])
                for _, history, selected, _ in results for row in history))
    write_rows(output / "routing_weights.csv", ("seed", "region", "nodes", *GEOMETRIES),
               (row for *_, weights in results for row in weights))
    methods = tuple(dict.fromkeys(row[2] for row in rows))
    summary = []
    paired = []
    for region in (*REGIONS, "Overall"):
        by_method = {method: np.array([row[3:] for row in rows if row[1:3] == (region, method)])
                     for method in methods}
        for method, metrics in by_method.items():
            summary.append((region, method, *metrics.mean(axis=0)))
        joint = by_method["Joint fine-tuning"]
        for method, metrics in by_method.items():
            if method != "Joint fine-tuning":
                paired.extend((seed, region, method, *delta)
                              for seed, delta in zip(MASK_SEEDS, joint - metrics))
    write_rows(output / "aggregate.csv", ("region", "method", "mean_roc_auc", "mean_ap"), summary)
    write_rows(output / "paired_changes.csv",
               ("seed", "region", "reference", "delta_roc_auc", "delta_ap"), paired)
    lines = [
        "# Joint fine-tuning", "",
        f"{layout.capitalize()} degree-matched experiment, seeds 1729–1733. "
        "Each run verifies the recorded equal-weight and frozen-router scores before training. "
        "Joint training starts from the selected frozen-router checkpoint. The equal-weight "
        "control starts from the selected equal-weight encoder. Both branches use fresh Adam "
        "state, the same training order, and five extra epochs at encoder learning rate 0.0001. "
        "The joint router uses learning rate 0.001. The decoder intercept trains with the encoder.", "",
        "Checkpoints are selected by mean validation ROC-AUC across the three regions. "
        "Epoch zero is eligible and ties favor the earliest epoch. Test metrics are pooled "
        "within seed and averaged across seeds.", "",
        "| Region | Method | Mean ROC-AUC | Mean AP |", "|---|---|---:|---:|",
    ]
    lines.extend(f"| {region} | {method} | {auc:.4f} | {ap:.4f} |"
                 for region, method, auc, ap in summary)
    lines.extend(["", "[Per-seed metrics](per_seed.csv) · [Validation epochs](validation_epochs.csv)"
                  " · [Paired changes](paired_changes.csv) · [Routing weights](routing_weights.csv)",
                  "", "[Equal-weight results](../equal_weight_mixed/README.md)"
                  " · [Frozen-router results](../frozen_router/README.md)"
                  " · [Shared-weight control](../global_router/README.md)", ""])
    report = "\n".join(lines)
    (output / "README.md").write_text(report, encoding="utf-8")
    print(report)



def write_report(layout, results, *, global_only=False):
    variant = "global_router" if global_only else "frozen_router"
    output = LAYOUTS[layout][1] / "degree_matched" / variant
    output.mkdir(parents=True, exist_ok=True)
    metric_columns = ("equal_roc_auc", "equal_ap", "routed_roc_auc", "routed_ap")
    write_rows(output / "per_seed.csv",
               ("seed", "encoder_epoch", "router_epoch", "region", *metric_columns),
               ((seed, encoder_epoch, router_epoch, region, *values)
                for seed, (encoder_epoch, router_epoch, _, scores, _) in zip(MASK_SEEDS, results)
                for region, values in scores.items()))
    write_rows(output / "validation_epochs.csv",
               ("seed", "router_epoch", *REGIONS, "mean_roc_auc", "selected"),
               ((*row, row[1] == selected) for _, selected, history, _, _ in results for row in history))
    write_rows(output / "routing_weights.csv", ("seed", "region", "nodes", *GEOMETRIES),
               (row for *_, alignments in results for row in alignments))

    setup = (
        "The control learns one softmax over three logits shared by every pair. "
        "The logits start at zero, giving the equal-weight baseline. "
        "The router uses no node curvature features."
        if global_only else
        "The 2→8→3 tanh/softmax router uses the training-standardized mean and population "
        "standard deviation of incident half-idle Ollivier–Ricci curvature on the visible "
        "graph, including bridges. Curvature features are cached by visible topology and "
        "node order, with one archive per split and mask seed."
    )
    lines = [
        "# Frozen encoder with shared geometry weights" if global_only
        else "# Frozen Ollivier–Ricci router", "",
        f"{layout.capitalize()} degree-matched experiment with mask seeds 1729–1733. "
        "The selected equal-weight checkpoint was replayed for each seed and its recorded "
        "validation and test scores reproduced exactly. The encoder and intercept stay frozen.", "",
        setup, "",
        "Checkpoint selection uses mean validation ROC-AUC across regions. "
        "Epoch zero is eligible and ties favor the earliest epoch. "
        "Test metrics are computed from pooled pairs within each seed and averaged across seeds.", "",
        "| Region | Equal-weight AUC | Equal-weight AP | Routed AUC | Routed AP | Δ AUC | Δ AP | AUC gains | AP gains |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for region in (*REGIONS, "Overall"):
        metrics = np.array([scores[region] for _, _, _, scores, _ in results])
        equal_auc, equal_ap, routed_auc, routed_ap = metrics.mean(axis=0)
        auc_gains, ap_gains = (metrics[:, 2:] > metrics[:, :2]).sum(axis=0)
        lines.append(f"| {region} | {equal_auc:.4f} | {equal_ap:.4f} | {routed_auc:.4f} | "
                     f"{routed_ap:.4f} | {routed_auc-equal_auc:+.4f} | {routed_ap-equal_ap:+.4f} | "
                     f"{auc_gains}/{len(results)} | {ap_gains}/{len(results)} |")
    lines.extend(["", "## Mean test routing weights", "",
                  "| True region | Hyperbolic | Euclidean | Spherical |", "|---|---:|---:|---:|"])
    for region in REGIONS:
        weights = np.mean([row[3:] for *_, alignments in results for row in alignments
                           if row[1] == region], axis=0)
        lines.append(f"| {region} | " + " | ".join(f"{value:.4f}" for value in weights) + " |")
    lines.extend(["", "[Per-seed metrics](per_seed.csv) · [Validation epochs](validation_epochs.csv)"
                  " · [Routing weights by seed](routing_weights.csv)", ""])
    report = "\n".join(lines)
    (output / "README.md").write_text(report, encoding="utf-8")
    print(report)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("layouts", nargs="*", metavar="LAYOUT", help=", ".join(LAYOUTS))
    parser.add_argument("--global-weights", action="store_true", help="Train shared geometry weights")
    parser.add_argument("--fine-tune", action="store_true", help="Jointly train encoder and router")
    args = parser.parse_args(argv)
    if args.fine_tune and args.global_weights:
        parser.error("--fine-tune uses the curvature-aware router")
    layouts = list(dict.fromkeys(args.layouts or ["spherical-center"]))
    if unknown := set(layouts) - LAYOUTS.keys():
        parser.error(f"Unknown layouts: {', '.join(sorted(unknown))}")
    with ProcessPoolExecutor(max_workers=4) as pool:
        for layout in layouts:
            tasks = ((layout, seed, args.global_weights) for seed in MASK_SEEDS)
            results = list(pool.map(partial(run_seed, finetune=args.fine_tune), tasks))
            if args.fine_tune:
                write_finetune_report(layout, results)
            else:
                write_report(layout, results, global_only=args.global_weights)


if __name__ == "__main__":
    main()
