"""Graph construction helpers for the mixed-geometry datasets."""

import cmath
import math
from collections import Counter
from itertools import product

import networkx as nx

from .curvatures import ollivier_curvature


def hyperbolic_patch(layers, trim_sectors=0, *, sides=8, tiles_per_vertex=4):
    """Reflect regular faces, optionally trimming eighths of the outer layer."""
    if tiles_per_vertex < 4 or tiles_per_vertex % 2 or 1 / sides + 1 / tiles_per_vertex >= 0.5:
        raise ValueError("Expected a hyperbolic tiling with even vertex degree at least four")
    radius_factor = 1 / math.tan(math.pi / sides)
    if tiles_per_vertex != 4:
        radius_factor /= math.tan(math.pi / tiles_per_vertex)
    radius = math.tanh(math.acosh(radius_factor) / 2)
    vertices = []
    buckets = {}
    tolerance = 1e-9

    def vertex_id(z):
        x, y = math.floor(z.real / tolerance), math.floor(z.imag / tolerance)
        for dx, dy in product((-1, 0, 1), repeat=2):
            for node in buckets.get((x + dx, y + dy), ()):
                if abs(z - vertices[node]) < tolerance:
                    return node
        node = len(vertices)
        buckets.setdefault((x, y), []).append(node)
        vertices.append(z)
        return node

    center = tuple(vertex_id(cmath.rect(radius, math.tau * i / sides)) for i in range(sides))
    faces = {frozenset(center): center}
    frontier = [center]
    for _ in range(1, layers):
        next_frontier = []
        for face in frontier:
            for i, first in enumerate(face):
                second = face[(i + 1) % sides]
                a, b = vertices[first], vertices[second]
                direction = (b - a) / (1 - a.conjugate() * b)
                axis = (direction / abs(direction)) ** 2
                reflected_face = [first, second]
                for offset in range(2, sides):
                    z = vertices[face[(i + offset) % sides]]
                    reflected = axis * ((z - a) / (1 - a.conjugate() * z)).conjugate()
                    reflected_face.append(vertex_id((reflected + a) / (1 + a.conjugate() * reflected)))
                key = frozenset(reflected_face)
                if key not in faces:
                    faces[key] = tuple(reflected_face)
                    next_frontier.append(faces[key])
        frontier = next_frontier

    if trim_sectors:
        for face in frontier:
            angle = cmath.phase(sum(vertices[node] for node in face)) % math.tau
            if angle < trim_sectors * math.tau / 8:
                del faces[frozenset(face)]

    graph = nx.Graph(tiles=len(faces))
    incidence = Counter()
    side_incidence = Counter()
    for face in faces.values():
        assert len(set(face)) == sides
        nx.add_cycle(graph, face)
        incidence.update(face)
        side_incidence.update(frozenset((u, v)) for u, v in zip(face, (*face[1:], face[0])))
    assert max(incidence.values()) <= tiles_per_vertex and max(side_incidence.values()) <= 2
    assert all(degree <= tiles_per_vertex for _, degree in graph.degree)
    boundary = set().union(*(side for side, count in side_incidence.items() if count == 1))
    assert boundary == {node for node in graph if incidence[node] != tiles_per_vertex}
    lengths = [
        2 * math.atanh(abs((vertices[u] - vertices[v]) /
                           (1 - vertices[u].conjugate() * vertices[v])))
        for u, v in graph.edges
    ]
    assert max(lengths) - min(lengths) < 1e-6
    for node in graph:
        z = vertices[node]
        graph.nodes[node].update(poincare_x=z.real, poincare_y=z.imag, interior=node not in boundary)
    return graph


def prepare(graph, region):
    graph = nx.relabel_nodes(graph, {node: f"{region}-{i}" for i, node in enumerate(graph)})
    nx.set_node_attributes(graph, region, "region")
    distances = dict(nx.all_pairs_shortest_path_length(graph, cutoff=3))
    for u, v in graph.edges:
        graph.edges[u, v].update(
            region=region,
            interior=graph.nodes[u]["interior"] and graph.nodes[v]["interior"],
            ollivier_ricci=round(ollivier_curvature(graph, u, v, distances), 12),
        )
    assert nx.is_connected(graph)
    assert any(data["interior"] for _, _, data in graph.edges(data=True))
    return graph


def bipyramid(sides):
    graph = nx.cycle_graph(sides)
    graph.add_edges_from((node, pole) for node in range(sides) for pole in (sides, sides + 1))
    return graph


def boundary_classes(graph):
    """Group boundary nodes by stable neighborhood color."""
    colors = {node: int(data["interior"]) for node, data in graph.nodes(data=True)}
    while True:
        signatures = {}
        refined = {
            node: signatures.setdefault(
                (colors[node], tuple(sorted(colors[neighbor] for neighbor in graph[node]))),
                len(signatures),
            )
            for node in graph
        }
        if len(signatures) == len(set(colors.values())):
            break
        colors = refined
    classes = {}
    for node, data in graph.nodes(data=True):
        if not data["interior"]:
            classes.setdefault(refined[node], []).append(node)
    return list(classes.values())


def joined(sphere, lattice, patch, endpoints):
    s1, s2, g, h = endpoints
    return join_with_two_bridges((sphere, lattice, patch), ((s1, g), (s2, h)))


def join_with_two_bridges(regions, bridges):
    """Join three regions in a tree and refresh the affected edge curvatures."""
    graph = nx.compose_all(regions)
    graph.add_edges_from(bridges, region="Bridge", interior=False)

    # A bridge cannot shorten a within-region path here. Only edges incident
    # to a bridge endpoint have changed endpoint neighborhoods.
    affected = {tuple(sorted((node, neighbor)))
                for bridge in bridges for node in bridge for neighbor in graph[node]}
    sources = {node for edge in affected for node in edge}
    sources.update(neighbor for node in tuple(sources) for neighbor in graph[node])
    distances = {node: nx.single_source_shortest_path_length(graph, node, cutoff=3)
                 for node in sources}
    for u, v in affected:
        graph.edges[u, v]["ollivier_ricci"] = round(
            ollivier_curvature(graph, u, v, distances), 12
        )
    return graph
