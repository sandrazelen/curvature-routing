"""Reproduce the triangle layout’s equal-hop routing evaluation."""

import csv
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import json

import numpy as np

from models.router import run_seed as run_router_seed
from models.link_prediction import (
    Example, GCN, HERE, MASK_SEEDS, MATCHED_METHODS, REGIONS, SEED, SIMPLE_TRIANGLE,
    load_graphs, matched_examples, path_scores, ranking_metrics, run_matched,
)

DATASET = HERE / SIMPLE_TRIANGLE
BASELINE = DATASET / "link_prediction" / "degree_matched" / "validation_selected"
OUTPUT = BASELINE.with_name("triangle_replication")
BASELINE_METHODS = MATCHED_METHODS[:2]
PARAMETERS = ("first", "bias_first", "second", "bias_second")
DESTINATION = OUTPUT / "routers"
METHODS = ("Equal weight", "Frozen router", "Continued equal weight", "Joint fine-tuning")
JOINT = OUTPUT.parent / "joint_finetuning"
COLUMNS = ("seed", "region", "method", "retained_pairs", "paired_accuracy", "roc_auc", "average_precision")


def read_rows(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def write_rows(path, columns, rows):
    with path.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(columns)
        writer.writerows(rows)


def save_checkpoints(seed, selected):
    for index, (method, (model, epoch)) in enumerate(selected.items()):
        variant = "degree" if index == 0 else "degree_curvature"
        np.savez(OUTPUT / f"{seed}_{variant}.npz", mask_seed=seed, epoch=epoch, method=method,
                 **dict(zip(PARAMETERS, model.parameters, strict=True)))


def score_checkpoints(seed, graphs):
    models = [GCN(np.random.default_rng(SEED), curvature=bool(i)) for i in range(2)]
    for variant, model in zip(("degree", "degree_curvature"), models, strict=True):
        with np.load(OUTPUT / f"{seed}_{variant}.npz") as checkpoint:
            model.parameters = [checkpoint[name] for name in PARAMETERS]
    manifest = [json.loads(line)["graph"]
                for line in (DATASET / "test" / "labels.jsonl").read_text().splitlines()]
    candidates = []
    pooled = defaultdict(list)
    equal_hop = defaultdict(list)
    for graph_id, (graph, visible, _, matched) in zip(
        manifest, matched_examples(graphs, seed, "test"), strict=True
    ):
        example = Example(graph, None, masked=(visible, matched), curvature=True)
        scores = np.column_stack([model.forward(example)[0] for model in models])
        hops = -np.asarray(path_scores(visible, matched))
        for region, labels in matched.items():
            selection = example.groups[region]
            positives, negatives = labels["positives"], labels["negatives"]
            count = len(positives)
            pos_scores, neg_scores = np.split(scores[selection], [count])
            pos_hops, neg_hops = np.split(hops[selection], [count])
            pooled[region].extend(zip(example.targets[selection], *scores[selection].T))
            same_hop = pos_hops == neg_hops
            decisions = (1 + np.sign(pos_scores[same_hop] - neg_scores[same_hop])) / 2
            distance_decisions = (1 + np.sign(neg_hops[same_hop] - pos_hops[same_hop])) / 2
            equal_hop[region].extend(np.column_stack((decisions, distance_decisions)))
            for i, (pos, neg) in enumerate(zip(positives, negatives, strict=True)):
                pair_id = f"{seed}:{graph_id}:{region}:{i + 1:02d}"
                for target, edge, distance, values in (
                    (1, pos, pos_hops[i], pos_scores[i]), (0, neg, neg_hops[i], neg_scores[i])
                ):
                    candidates.append((pair_id, f"{pair_id}:{target}", seed, graph_id, region,
                                       target, *sorted(edge), distance, bool(same_hop[i]), *values))
    write_rows(OUTPUT / f"{seed}_test_scores.csv",
               ("pair_id", "candidate_id", "mask_seed", "graph", "region", "target",
                "endpoint_u", "endpoint_v", "hop_distance", "equal_hop", "degree_logit",
                "degree_curvature_logit"), candidates)
    results = {}
    paired = []
    for region in REGIONS:
        targets, *logits = np.asarray(pooled[region]).T
        for method, values in zip(BASELINE_METHODS, logits, strict=True):
            results[region, method] = ranking_metrics(targets, values)
        degree, curvature, distance = np.mean(equal_hop[region], axis=0)
        assert distance == 0.5
        paired.append((seed, region, len(equal_hop[region]), len(targets) // 2,
                       degree, curvature, curvature - degree, distance))
    return results, paired


def replicate_seed(seed):
    splits = [list(load_graphs(split, dataset=DATASET))
              for split in ("train", "validation", "test")]
    assert tuple(map(len, splits)) == (480, 80, 80)
    history = [row for row in read_rows(BASELINE / "validation_epochs.csv")
               if int(row["mask_seed"]) == seed]
    epochs = max(int(row["epoch"]) for row in history)
    results, counts, _, selected = run_matched(
        *splits, seed, epochs, on_selected=partial(save_checkpoints, seed)
    )
    expected_counts = [
        (seed, row["split"], row["region"], int(row["masked_positives"]),
         int(row["matched_positives"]))
        for row in read_rows(BASELINE / "matching.csv") if int(row["mask_seed"]) == seed
    ]
    assert counts == expected_counts
    expected_epochs = {(seed, row["method"]): int(row["epoch"])
                       for row in history if row["selected"] == "True"}
    comparisons = []
    for key, expected in expected_epochs.items():
        comparisons.append((seed, key[1], expected, selected[key], selected[key] - expected))
    scored, paired = score_checkpoints(seed, splits[2])
    assert all(scored[key] == results[key] for key in scored)
    expected_metrics = {
        (row["region"], row["method"]): (float(row["roc_auc"]), float(row["average_precision"]))
        for row in read_rows(BASELINE / "per_seed.csv") if int(row["mask_seed"]) == seed
    }
    metrics = []
    for (region, method), values in scored.items():
        for label, value, expected in zip(
            ("ROC-AUC", "AP"), values, expected_metrics[region, method], strict=True
        ):
            metrics.append((seed, region, method, label, expected, value, value - expected))
    print(f"Finished seed {seed}", flush=True)
    return comparisons, metrics, paired


def replicate_baselines(workers):
    OUTPUT.mkdir(exist_ok=True)
    if workers == 1:
        runs = list(map(replicate_seed, MASK_SEEDS))
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            runs = list(pool.map(replicate_seed, MASK_SEEDS))
    columns = ("mask_seed", "region", "retained", "matched", "coverage", "degree_accuracy",
               "degree_curvature_accuracy", "curvature_minus_degree", "shortest_path_accuracy")
    paired = [row for _, _, rows in runs for row in rows]
    write_rows(OUTPUT / "equal_hop_by_seed.csv", columns,
               ((seed, region, retained, matched, retained / matched, *values)
                for seed, region, retained, matched, *values in paired))
    summary = []
    for region, expected in zip(REGIONS, (766, 253, 235), strict=True):
        region_rows = [row for row in paired if row[1] == region]
        retained, matched = (sum(row[i] for row in region_rows) for i in (2, 3))
        assert retained == expected
        summary.append(("five-seed mean", region, retained, matched, retained / matched,
                        *np.mean([row[4:] for row in region_rows], axis=0)))
    write_rows(OUTPUT / "equal_hop_summary.csv", columns, summary)
    write_rows(OUTPUT / "selected_epochs.csv",
               ("mask_seed", "method", "original_epoch", "replicated_epoch", "difference"),
               (row for rows, _, _ in runs for row in rows))
    write_rows(OUTPUT / "full_test_metrics.csv",
               ("mask_seed", "region", "method", "metric", "original", "replication", "difference"),
               (row for _, rows, _ in runs for row in rows))


def score_test(seed, examples, scores):
    saved = {
        (row["graph"], row["region"], int(row["target"]), row["endpoint_u"], row["endpoint_v"]): row
        for row in read_rows(OUTPUT / f"{seed}_test_scores.csv")
    }
    graph_ids = (json.loads(line)["graph"]
                 for line in (DATASET / "test" / "labels.jsonl").read_text().splitlines())
    graphs = load_graphs("test", dataset=DATASET)
    test = iter(zip(examples, *(scores[method] for method in METHODS), strict=True))
    candidates = []
    pairs = defaultdict(list)
    for graph_id, (_, visible, _, matched) in zip(
        graph_ids, matched_examples(graphs, seed, "test"), strict=True
    ):
        if not any(labels["positives"] for labels in matched.values()):
            continue
        example, *logits = next(test)
        hops = -np.asarray(path_scores(visible, matched))
        for region, labels in matched.items():
            selection = example.groups[region]
            targets = example.targets[selection]
            edges = labels["positives"] + labels["negatives"]
            for edge, target, hop, *values in zip(
                edges, targets, hops[selection], *(v[selection] for v in logits), strict=True
            ):
                row = saved.pop((graph_id, region, target, *sorted(edge)))
                assert int(row["hop_distance"]) == hop
                candidates.append((row["pair_id"], row["candidate_id"], region, target, hop,
                                   row["equal_hop"], *values))
                if row["equal_hop"] == "True":
                    pairs[row["pair_id"]].append((region, target, hop, values))
    assert next(test, None) is None and not saved
    write_rows(DESTINATION / f"{seed}_test_scores.csv",
               ("pair_id", "candidate_id", "region", "target", "hop_distance", "equal_hop", *METHODS),
               candidates)
    grouped = defaultdict(list)
    for pair in pairs.values():
        (region, positive, hop, p), (negative_region, negative, other_hop, n) = pair
        assert (positive, negative, region, hop) == (1, 0, negative_region, other_hop)
        grouped[region].append((p, n))
    rows = []
    for region in (*REGIONS, "Overall"):
        positives, negatives = np.asarray(
            grouped[region] if region != "Overall" else [pair for group in grouped.values() for pair in group]
        ).transpose(1, 2, 0)
        count = positives.shape[1]
        for method, p, n in zip(METHODS, positives, negatives, strict=True):
            accuracy = np.mean((1 + np.sign(p - n)) / 2)
            auc, ap = ranking_metrics(np.repeat([1, 0], count), np.r_[p, n])
            rows.append((seed, region, method, count, accuracy, auc, ap))
    write_rows(DESTINATION / f"{seed}_equal_hop.csv", COLUMNS, rows)
    return rows


def replay(seed):
    rows, _, epochs, _ = run_router_seed(("triangle", seed, False), finetune=True, on_test_scores=score_test)
    expected = {(r["region"], r["method"]): (float(r["roc_auc"]), float(r["average_precision"]))
                for r in read_rows(JOINT / "per_seed.csv") if int(r["seed"]) == seed}
    assert {(region, method): (auc, ap) for _, region, method, auc, ap in rows} == expected
    assert epochs == {r["method"]: int(r["epoch"])
                      for r in read_rows(JOINT / "validation_epochs.csv")
                      if int(r["seed"]) == seed and r["selected"] == "True"}


def evaluate_routers(workers):
    DESTINATION.mkdir(exist_ok=True)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        list(pool.map(replay, MASK_SEEDS))
    rows = [row for seed in MASK_SEEDS for row in read_rows(DESTINATION / f"{seed}_equal_hop.csv")]
    counts = Counter()
    groups = defaultdict(list)
    for row in rows:
        region, method = row["region"], row["method"]
        counts[region, method] += int(row["retained_pairs"])
        groups[region, method].append([float(row[key]) for key in COLUMNS[4:]])
    for region, count in zip((*REGIONS, "Overall"), (766, 253, 235, 1254), strict=True):
        assert all(counts[region, method] == count for method in METHODS)
    summary = [(region, method, counts[region, method], *np.mean(metrics, axis=0))
               for (region, method), metrics in groups.items()]
    write_rows(DESTINATION / "equal_hop_summary.csv", COLUMNS[1:], summary)


def run(workers=1):
    replicate_baselines(workers)
    evaluate_routers(workers)
