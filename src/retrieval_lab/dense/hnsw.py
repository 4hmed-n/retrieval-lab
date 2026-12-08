"""A hand-written HNSW-style graph index.

Implements the Hierarchical Navigable Small World graph of Malkov & Yashunin,
"Approximate nearest neighbor algorithm based on navigable small world graphs"
(IEEE TPAMI 2018), with two documented simplifications:

* the neighbour-selection heuristic (Algorithm 4) is replaced by plain "keep the
  ``M`` most similar candidates" (Algorithm 1), which is cheaper to build and
  slightly less accurate;
* the graph is built by sequential insertion; deletions are not supported.

The similarity is the dot product of L2-normalised vectors, i.e. cosine
similarity, so "higher is better" holds everywhere and no distance conversion
is needed.

Layer assignment follows the paper: ``floor(-ln(u) * level_mult)`` with
``level_mult = 1 / ln(M)`` and ``u`` uniform in ``(0, 1)``, so the number of
nodes decays exponentially with the level.  Layer 0 keeps up to ``2 * M``
neighbours, upper layers up to ``M``.
"""

from __future__ import annotations

import heapq
import math

import numpy as np

from retrieval_lab.dense.base import l2_normalize

__all__ = ["HnswIndex"]


class HnswIndex:
    """Approximate cosine search over a multi-layer proximity graph."""

    name = "hnsw"

    def __init__(
        self,
        vectors: np.ndarray,
        *,
        m: int = 16,
        ef_construction: int = 64,
        ef_search: int | None = None,
        seed: int = 0,
    ) -> None:
        if m < 2:
            raise ValueError("m must be at least 2")
        if ef_construction < 1:
            raise ValueError("ef_construction must be positive")
        matrix = np.asarray(vectors, dtype=np.float32)
        if matrix.ndim != 2:
            raise ValueError("vectors must be a 2-D array")
        self._vectors = np.ascontiguousarray(l2_normalize(matrix))
        self._m = m
        self._m0 = 2 * m
        self._ef_construction = ef_construction
        self._ef_search = ef_search
        self._level_mult = 1.0 / math.log(m)
        self._rng = np.random.default_rng(seed)
        self._graphs: list[dict[int, list[int]]] = []
        self._levels = np.zeros(self.n_vectors, dtype=np.int64)
        self._entry_point = -1
        self._max_level = -1
        for node in range(self.n_vectors):
            self._insert(node)

    # ------------------------------------------------------------- properties

    @property
    def n_vectors(self) -> int:
        """Number of indexed vectors."""
        return int(self._vectors.shape[0])

    @property
    def max_level(self) -> int:
        """Highest layer of the graph (``-1`` for an empty index)."""
        return self._max_level

    @property
    def level(self) -> np.ndarray:
        """Layer assigned to every node."""
        return self._levels

    def neighbours(self, node: int, layer: int = 0) -> list[int]:
        """Neighbours of ``node`` at ``layer``."""
        if layer >= len(self._graphs):
            return []
        return list(self._graphs[layer].get(node, ()))

    # ------------------------------------------------------------------ build

    def _random_level(self) -> int:
        return int(-math.log(1.0 - self._rng.random()) * self._level_mult)

    def _similarities(self, query: np.ndarray, nodes: list[int]) -> np.ndarray:
        if not nodes:
            return np.zeros(0, dtype=np.float32)
        result: np.ndarray = self._vectors[nodes] @ query
        return result

    def _greedy(self, query: np.ndarray, entry: int, layer: int) -> int:
        """Descend one layer, always moving to the most similar neighbour."""
        graph = self._graphs[layer]
        current = entry
        current_sim = float(self._vectors[current] @ query)
        improved = True
        while improved:
            improved = False
            candidates = [nb for nb in graph.get(current, ()) if nb != current]
            if not candidates:
                break
            sims = self._similarities(query, candidates)
            best = int(np.argmax(sims))
            if float(sims[best]) > current_sim:
                current = candidates[best]
                current_sim = float(sims[best])
                improved = True
        return current

    def _search_layer(
        self,
        query: np.ndarray,
        entry_points: list[int],
        ef: int,
        layer: int,
    ) -> list[tuple[float, int]]:
        """Beam search over ``layer``; returns ``(similarity, node)`` best first."""
        graph = self._graphs[layer]
        visited = set(entry_points)
        sims = self._similarities(query, entry_points)
        # heapq is a min-heap, so negated similarities give a max-heap.
        candidates: list[tuple[float, int]] = [
            (-float(sim), node) for sim, node in zip(sims, entry_points, strict=True)
        ]
        heapq.heapify(candidates)
        results: list[tuple[float, int]] = [
            (float(sim), node) for sim, node in zip(sims, entry_points, strict=True)
        ]
        while candidates:
            neg_sim, node = heapq.heappop(candidates)
            sim = -neg_sim
            if len(results) >= ef and sim < results[-1][0]:
                break
            unvisited = [nb for nb in graph.get(node, ()) if nb not in visited]
            if not unvisited:
                continue
            visited.update(unvisited)
            new_sims = self._similarities(query, unvisited)
            for new_sim, neighbour in zip(new_sims, unvisited, strict=True):
                value = float(new_sim)
                if len(results) < ef or value > results[-1][0]:
                    heapq.heappush(candidates, (-value, neighbour))
                    results.append((value, neighbour))
                    results.sort(key=lambda item: (-item[0], item[1]))
                    del results[ef:]
        results.sort(key=lambda item: (-item[0], item[1]))
        return results

    def _connect(self, layer: int, node: int, neighbours: list[int]) -> None:
        graph = self._graphs[layer]
        limit = self._m0 if layer == 0 else self._m
        graph[node] = list(neighbours[:limit])
        for neighbour in graph[node]:
            links = graph.setdefault(neighbour, [])
            if node in links or neighbour == node:
                continue
            links.append(node)
            if len(links) > limit:
                sims = self._similarities(self._vectors[neighbour], links)
                keep = np.lexsort((np.arange(len(links)), -sims))[:limit]
                graph[neighbour] = [links[int(i)] for i in keep]

    def _insert(self, node: int) -> None:
        level = self._random_level()
        self._levels[node] = level
        while len(self._graphs) <= level:
            self._graphs.append({})
        query = self._vectors[node]
        if self._entry_point < 0:
            self._entry_point = node
            self._max_level = level
            for layer in range(level + 1):
                self._graphs[layer][node] = []
            return
        entry = self._entry_point
        for layer in range(self._max_level, level, -1):
            entry = self._greedy(query, entry, layer)
        entry_points = [entry]
        for layer in range(min(level, self._max_level), -1, -1):
            found = self._search_layer(query, entry_points, self._ef_construction, layer)
            limit = self._m0 if layer == 0 else self._m
            self._connect(layer, node, [candidate for _, candidate in found[:limit]])
            entry_points = [candidate for _, candidate in found[: self._ef_construction]]
        if level > self._max_level:
            self._entry_point = node
            self._max_level = level

    # ------------------------------------------------------------------ query

    def search(self, vector: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
        """Return ``(indices, scores)`` of up to ``k`` approximate neighbours."""
        if k <= 0 or self.n_vectors == 0:
            return np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.float32)
        query = l2_normalize(np.asarray(vector, dtype=np.float32).reshape(1, -1))[0]
        ef = max(self._ef_search or 0, k, 1)
        entry = self._entry_point
        for layer in range(self._max_level, 0, -1):
            entry = self._greedy(query, entry, layer)
        found = self._search_layer(query, [entry], ef, 0)[:k]
        indices = np.array([node for _, node in found], dtype=np.int64)
        scores = np.array([sim for sim, _ in found], dtype=np.float32)
        return indices, scores
