"""Exact half-idle Ollivier–Ricci curvature on unweighted graph edges."""
from collections import Counter
from math import lcm

import networkx as nx


def ollivier_curvature(graph, u, v, distances):
    """Exact W1 transport for half-idle walks using integer min-cost flow.

    Cancel shared mass, then transport the remaining surplus to the deficits.
    Scaling by a common denominator makes every flow quantity an integer.
    """
    du, dv = graph.degree[u], graph.degree[v]
    scale = lcm(2 * du, 2 * dv)
    balance = Counter({u: scale // 2})
    for node in graph[u]:
        balance[node] += scale // (2 * du)
    balance[v] -= scale // 2
    for node in graph[v]:
        balance[node] -= scale // (2 * dv)
    transport = nx.DiGraph()
    for node, mass in balance.items():
        if mass:
            transport.add_node(node, demand=-mass)
    for source, surplus in balance.items():
        if surplus > 0:
            for target, deficit in balance.items():
                if deficit < 0:
                    transport.add_edge(source, target, weight=distances[source][target], capacity=scale)
    cost, _ = nx.network_simplex(transport) if transport else (0, {})
    return 1 - cost / scale  # Every measured edge has distance one.
