"""Run equal-weight mixed-curvature link prediction on the original matched pairs."""

import argparse

import numpy as np

from data.generate import SIMPLE_TRIANGLE
from .link_prediction import (
    GCN, HERE, HIDDEN, MASK_SEEDS, TWO_BRIDGE_RESULTS, VARYING_CENTER_DATASET,
    load_graphs, run_matched, write_matched,
)

HEAD_DIMENSION = 6


def squared_distance(left, right, geometry):
    """Return squared geodesic distance and gradients in the two head coordinates."""
    difference = left - right
    squared_difference = np.sum(difference**2, axis=1, keepdims=True)
    if geometry == "euclidean":
        return squared_difference, 2 * difference, -2 * difference

    left_norm = 1 + np.sum(left**2, axis=1, keepdims=True)
    right_norm = 1 + np.sum(right**2, axis=1, keepdims=True)
    if geometry == "hyperbolic":
        # The hyperboloid point is (sqrt(1 + ||x||²), x).
        left_time, right_time = np.sqrt(left_norm), np.sqrt(right_norm)
        time_difference = left_time - right_time
        argument = np.maximum((squared_difference - time_difference**2) / 4, 0)
        root = np.sqrt(argument)
        angle = np.arcsinh(root)
        derivative = 4 * np.divide(angle, root, out=np.ones_like(root),
                                   where=root > 0) / np.sqrt(1 + argument)
        left_gradient = (difference - time_difference * left / left_time) / 2
        right_gradient = (-difference + time_difference * right / right_time) / 2
    else:
        # Inverse stereographic projection places each point on the unit sphere.
        denominator = left_norm * right_norm
        chord = squared_difference / denominator
        argument = np.clip(chord, 0, 1 - 1e-12)
        root = np.sqrt(argument)
        angle = np.arcsin(root)
        derivative = 4 * np.divide(angle, root, out=np.ones_like(root),
                                   where=root > 0) / np.sqrt(1 - argument)
        derivative = np.where(chord < 1 - 1e-12, derivative, 0)
        left_gradient = 2 * difference / denominator - 2 * chord * left / left_norm
        right_gradient = -2 * difference / denominator - 2 * chord * right / right_norm
    return 4 * angle**2, derivative * left_gradient, derivative * right_gradient


class MixedCurvatureGCN(GCN):
    def __init__(self, rng):
        super().__init__(rng)
        first, bias, _, _ = self.parameters
        width = 3 * HEAD_DIMENSION
        # Small initial coordinates keep distances comparable across the three heads.
        heads = rng.uniform(-0.05, 0.05, (HIDDEN, width))
        self.parameters = [first, bias, heads, np.zeros(width), np.zeros(1)]
        self.first_moment = [np.zeros_like(value) for value in self.parameters]
        self.second_moment = [np.zeros_like(value) for value in self.parameters]

    def pair_distances(self, graph):
        first, bias, heads, offsets, _ = self.parameters
        preactivation = graph.features @ first + bias
        features = graph.aggregate(np.maximum(preactivation, 0))
        coordinates = features @ heads + offsets
        distances, left_gradients, right_gradients = [], [], []
        for index, geometry in enumerate(("hyperbolic", "euclidean", "spherical")):
            selection = slice(index * HEAD_DIMENSION, (index + 1) * HEAD_DIMENSION)
            left = coordinates[graph.left, selection]
            right = coordinates[graph.right, selection]
            # At the projection origin, spherical distances have twice the
            # local scale of Euclidean and hyperboloid spatial coordinates.
            scale = 0.5 if geometry == "spherical" else 1.0
            distance, left_grad, right_grad = squared_distance(left * scale, right * scale,
                                                              geometry)
            distances.append(distance[:, 0])
            left_gradients.append(left_grad * scale)
            right_gradients.append(right_grad * scale)
        return (np.column_stack(distances), features, preactivation,
                np.concatenate(left_gradients, axis=1), np.concatenate(right_gradients, axis=1))

    def forward(self, graph):
        distances, *state = self.pair_distances(graph)
        return (self.parameters[-1] - np.mean(distances, axis=1), *state)

    def train_step(self, graph, learning_rate=0.001):
        if not len(graph.targets):
            return
        logits, features, preactivation, left_gradients, right_gradients = self.forward(graph)
        probability = 1 / (1 + np.exp(-np.clip(logits, -60, 60)))
        residual = (probability - graph.targets) / len(logits)
        distance_gradient = np.broadcast_to(-residual[:, None] / 3, (len(residual), 3))
        self.update_from_distances(graph, (features, preactivation, left_gradients, right_gradients),
                                   residual, distance_gradient, learning_rate)

    def update_from_distances(self, graph, state, residual, distance_gradient, learning_rate):
        features, preactivation, left_gradients, right_gradients = state
        pair_gradient = np.repeat(distance_gradient, HEAD_DIMENSION, axis=1)
        gradient = np.zeros((len(graph.features), 3 * HEAD_DIMENSION))
        np.add.at(gradient, graph.left, pair_gradient * left_gradients)
        np.add.at(gradient, graph.right, pair_gradient * right_gradients)
        hidden_gradient = graph.aggregate(gradient @ self.parameters[2].T)
        hidden_gradient *= preactivation > 0
        self.update_parameters((
            graph.features.T @ hidden_gradient, hidden_gradient.sum(axis=0),
            features.T @ gradient, gradient.sum(axis=0), np.array([residual.sum()]),
        ), learning_rate)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    datasets = {
        "spherical-center": (HERE, TWO_BRIDGE_RESULTS),
        "rotating-center": (VARYING_CENTER_DATASET, VARYING_CENTER_DATASET / "link_prediction"),
        "triangle": (HERE / SIMPLE_TRIANGLE, HERE / SIMPLE_TRIANGLE / "link_prediction"),
    }
    parser.add_argument("layouts", nargs="*", metavar="LAYOUT", help=", ".join(datasets))
    args = parser.parse_args(argv)
    for layout in args.layouts or datasets:
        if layout not in datasets:
            parser.error(f"Unknown layout {layout!r}")
        dataset, directory = datasets[layout]
        splits = [list(load_graphs(split, dataset=dataset))
                  for split in ("train", "validation", "test")]
        runs, counts, history, selected = [], [], [], {}
        for seed in MASK_SEEDS:
            results, coverage, scores, best = run_matched(
                *splits, seed, 5, mixed_model=MixedCurvatureGCN
            )
            runs.append(results)
            counts.extend(coverage)
            history.extend(scores)
            selected.update(best)
            print(f"{layout}: completed mask seed {seed}", flush=True)
        write_matched(directory / "degree_matched" / "equal_weight_mixed",
                      runs, counts, 5, history=history, selected=selected,
                      split_sizes=tuple(map(len, splits)), mixed=True)


if __name__ == "__main__":
    main()
