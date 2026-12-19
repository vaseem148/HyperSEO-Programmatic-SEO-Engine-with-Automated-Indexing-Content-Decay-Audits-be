"""Internal link graph: distances, click depth (BFS from home), orphans and PageRank (numpy)."""

import math
from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

EARTH_RADIUS_KM = 6371.0088


def haversine_km(
    lat: float, lng: float, lats: npt.NDArray[np.float64], lngs: npt.NDArray[np.float64]
) -> npt.NDArray[np.float64]:
    """Great-circle distance from one point to many (vectorised)."""
    phi1, phi2 = math.radians(lat), np.radians(lats)
    half_lat = (phi2 - phi1) / 2.0
    half_lng = np.radians(lngs - lng) / 2.0
    a = np.sin(half_lat) ** 2 + math.cos(phi1) * np.cos(phi2) * np.sin(half_lng) ** 2
    distance: npt.NDArray[np.float64] = 2.0 * EARTH_RADIUS_KM * np.arcsin(np.sqrt(a))
    return distance


@dataclass(frozen=True)
class GraphMetrics:
    depth: list[int | None]  # None: unreachable from home
    inlinks: list[int]
    pagerank: npt.NDArray[np.float64]


def click_depth(n: int, edges: Sequence[tuple[int, int]], roots: Sequence[int]) -> list[int | None]:
    """Breadth-first search from the home page(s): the fewest clicks needed to reach each page."""
    adjacency: list[list[int]] = [[] for _ in range(n)]
    for src, dst in edges:
        adjacency[src].append(dst)
    depth: list[int | None] = [None] * n
    queue: deque[int] = deque()
    for root in roots:
        depth[root] = 0
        queue.append(root)
    while queue:
        node = queue.popleft()
        next_depth = (depth[node] or 0) + 1
        for target in adjacency[node]:
            if depth[target] is None:
                depth[target] = next_depth
                queue.append(target)
    return depth


def pagerank(
    n: int,
    edges: Sequence[tuple[int, int]],
    *,
    damping: float = 0.85,
    tolerance: float = 1e-9,
    max_iterations: int = 100,
) -> npt.NDArray[np.float64]:
    """Power iteration. Dangling pages spread their rank evenly; ranks sum to 1."""
    if n == 0:
        return np.zeros(0)
    unique = sorted(set(edges))
    src = np.fromiter((e[0] for e in unique), dtype=np.int64, count=len(unique))
    dst = np.fromiter((e[1] for e in unique), dtype=np.int64, count=len(unique))
    out_degree = np.bincount(src, minlength=n).astype(np.float64)
    dangling = out_degree == 0
    rank = np.full(n, 1.0 / n)
    for _ in range(max_iterations):
        share = np.zeros(n)
        np.divide(rank, out_degree, out=share, where=~dangling)
        incoming = np.bincount(dst, weights=share[src], minlength=n)
        new = (1.0 - damping) / n + damping * (incoming + rank[dangling].sum() / n)
        delta = float(np.abs(new - rank).sum())
        rank = new
        if delta < tolerance:
            break
    total: float = float(rank.sum())
    out: npt.NDArray[np.float64] = rank / total
    return out


def graph_metrics(n: int, edges: Sequence[tuple[int, int]], roots: Sequence[int]) -> GraphMetrics:
    inlinks = [0] * n
    for src, dst in set(edges):
        if src != dst:
            inlinks[dst] += 1
    return GraphMetrics(click_depth(n, edges, roots), inlinks, pagerank(n, edges))
