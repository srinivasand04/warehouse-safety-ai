"""Proximity graph: which pairs of objects are close enough to be worth checking.

Checking every pair is O(n^2). A radius graph links only objects within R meters
(a k-d tree finds them in ~O(n log n)), and a k-nearest cap bounds the work in a crowd.
R is chosen from physics: two objects closing at v_max for the TTC horizon cover
v_max * horizon meters, so anything farther apart cannot collide in time.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.spatial import cKDTree

EdgeArray = NDArray[np.intp]  # (E, 2), i < j


def radius_graph(xy: ArrayLike, radius_m: float, k_max: int | None = None) -> EdgeArray:
    """Undirected edges (i, j), i < j, between points closer than `radius_m`.

    k_max: keep an edge only if it is among the k nearest neighbours of at least one
    endpoint (so a node in a crowd keeps its closest neighbours, never loses all edges).
    """
    pts = np.asarray(xy, dtype=float).reshape(-1, 2)
    if len(pts) < 2:
        return np.empty((0, 2), dtype=np.intp)
    edges = cKDTree(pts).query_pairs(r=radius_m, output_type="ndarray").astype(np.intp)
    if len(edges) == 0 or k_max is None:
        return _sorted(edges)
    d = np.linalg.norm(pts[edges[:, 0]] - pts[edges[:, 1]], axis=1)
    rank = _neighbour_rank(edges, d, len(pts))
    keep = (rank[:, 0] < k_max) | (rank[:, 1] < k_max)
    return _sorted(edges[keep])


def bipartite_edges(edges: EdgeArray, cls: list[str], a: str, b: str) -> EdgeArray:
    """Edges joining class `a` to class `b`, oriented as (index_of_a, index_of_b)."""
    out = []
    for i, j in edges:
        if cls[i] == a and cls[j] == b:
            out.append((i, j))
        elif cls[i] == b and cls[j] == a:
            out.append((j, i))
    return np.array(out, dtype=np.intp).reshape(-1, 2)


def _neighbour_rank(edges: EdgeArray, d: NDArray[np.float64], n: int) -> NDArray[np.intp]:
    """rank[e, c]: position of edge e among the edges of node edges[e, c], nearest first."""
    rank = np.empty_like(edges)
    seen = np.zeros(n, dtype=np.intp)
    for e in np.argsort(d, kind="stable"):  # visit edges nearest-first
        for c in (0, 1):
            node = edges[e, c]
            rank[e, c] = seen[node]
            seen[node] += 1
    return rank


def _sorted(edges: EdgeArray) -> EdgeArray:
    if len(edges) == 0:
        return np.empty((0, 2), dtype=np.intp)
    e = np.sort(edges, axis=1)
    return e[np.lexsort((e[:, 1], e[:, 0]))]
