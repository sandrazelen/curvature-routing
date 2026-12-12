# Curvature-Aware Routing for Mixed-Geometry Graph Neural Networks

The experiments evaluate curvature-aware routing for link prediction on synthetic graphs with spherical, Euclidean, and hyperbolic regions.

## Setup

From the repository root, using Python 3.14:

```sh
python3.14 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

## Reproduce the report

Run these commands in order:

| Command | Report output |
| --- | --- |
| `python main.py generate --layout all` | Generates the three graph layouts and writes the graph counts and curvature statistics for Tables 4–6. |
| `python main.py run --layout all` | Runs the baselines and routing models for Tables 2 and 7. |
| `python main.py equal-hop` | Reproduces Table 3 on the 1,254 triangle test pairs matched by endpoint degree and hop distance. |

The experiments run on CPU with mask seeds 1729–1733. The first run computes curvature features and generates the data locally.

## Find the results

The [results directory](results/) includes the CSVs behind the report tables.

- **Table 2** uses each layout’s `degree_matched/` summaries.
- **Table 3** uses the [equal-hop routing summary](results/trianglebridge/simpletriangle/link_prediction/degree_matched/triangle_replication/routers/equal_hop_summary.csv).
- **Tables 4–6** use the [graph and curvature statistics](results/regional_edge_curvature_statistics.csv).
- **Table 7** uses each layout’s `unmatched_curvature/aggregate.csv`.
