"""City road network with Dijkstra shortest paths for DispatchR."""

from typing import Dict, List

import networkx as nx

from .constants import CANONICAL_CITY_EDGES


class CityGraph:
    """Canonical 20-node city road network with pre-computed shortest paths."""

    def __init__(self):
        self.graph = nx.Graph()
        for u, v, data in CANONICAL_CITY_EDGES:
            self.graph.add_edge(u, v, **data)
        self._precompute_paths()
        self._undisrupted_lengths = self._path_lengths

    def reset(self) -> None:
        """Undo road disruptions from the previous episode."""
        changed = False
        for u, v, data in CANONICAL_CITY_EDGES:
            if self.graph[u][v]["weight"] != data["weight"]:
                self.graph[u][v]["weight"] = data["weight"]
                changed = True
        if changed:
            self._precompute_paths()

    def _precompute_paths(self) -> None:
        """Pre-compute all-pairs shortest path lengths for O(1) lookups."""
        self._path_lengths: Dict[int, Dict[int, float]] = {}
        self._paths: Dict[int, Dict[int, List[int]]] = {}
        for source in self.graph.nodes():
            lengths, paths = nx.single_source_dijkstra(self.graph, source, weight="weight")
            self._path_lengths[int(source)] = {int(k): float(v) for k, v in lengths.items()}
            self._paths[int(source)] = {int(k): [int(n) for n in v] for k, v in paths.items()}

    def update_edge_weight(self, u: int, v: int, new_weight: float) -> None:
        """Update edge weight and recompute all shortest paths.

        Called by event_scheduler when bridge collapse or traffic accident
        changes road conditions. For a 20-node graph, full recomputation is
        fast enough to guarantee correctness.
        """
        self.graph[u][v]["weight"] = new_weight
        self._precompute_paths()

    def travel_time(self, origin: int, destination: int) -> float:
        """Return shortest travel time in minutes between two nodes."""
        return self._path_lengths.get(origin, {}).get(destination, float("inf"))

    def path(self, origin: int, destination: int) -> List[int]:
        """Return shortest path (list of nodes) between two nodes."""
        return self._paths.get(origin, {}).get(destination, [])

    def nodes(self) -> List[int]:
        return list(self.graph.nodes())

    def reference_time(self, station_nodes: List[int], destination: int) -> float:
        """Travel time from the nearest home station on undisrupted roads.

        Used to normalise response times. It is a fixed yardstick, not an
        optimal schedule: a unit staged close by can beat it.
        """
        return min(self._undisrupted_lengths[n][destination] for n in station_nodes)
