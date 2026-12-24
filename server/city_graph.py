"""City road network with Dijkstra shortest paths for DispatchR."""

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import networkx as nx

from .constants import CANONICAL_CITY_EDGES, NODE_ZONES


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

    def save_paths(self, path: Path) -> None:
        """Save pre-computed paths to JSON for fast reload."""
        data = {
            "path_lengths": self._path_lengths,
            "paths": {str(k): {str(kk): vv for kk, vv in v.items()} for k, v in self._paths.items()},
        }
        path.write_text(json.dumps(data))

    def load_paths(self, path: Path) -> None:
        """Load pre-computed paths from JSON."""
        data = json.loads(path.read_text())
        self._path_lengths = {int(k): {int(kk): vv for kk, vv in v.items()} for k, v in data["path_lengths"].items()}
        self._paths = {int(k): {int(kk): vv for kk, vv in v.items()} for k, v in data["paths"].items()}

    def update_edge_weight(self, u: int, v: int, new_weight: float) -> None:
        """Update edge weight and recompute all shortest paths.

        Called by event_scheduler when bridge collapse or traffic accident
        changes road conditions. For a 20-node graph, full recomputation is
        fast enough to guarantee correctness.
        """
        if not self.graph.has_edge(u, v):
            return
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

    def edges(self) -> List[Tuple[int, int, Dict]]:
        return list(self.graph.edges(data=True))

    def neighbors(self, node: int) -> List[int]:
        return list(self.graph.neighbors(node))

    def zone(self, node: int) -> str:
        return NODE_ZONES.get(node, "unknown")

    def nodes_in_zone(self, zone: str) -> List[int]:
        return [n for n, z in NODE_ZONES.items() if z == zone]

    def all_nodes_within(self, origin: int, threshold: float) -> List[int]:
        """Return all nodes reachable within threshold minutes."""
        return [n for n, d in self._path_lengths.get(origin, {}).items() if d <= threshold]

    def reference_time(self, station_nodes: List[int], destination: int) -> float:
        """Travel time from the nearest home station on undisrupted roads.

        Used to normalise response times. It is a fixed yardstick, not an
        optimal schedule: a unit staged close by can beat it.
        """
        return min(self._undisrupted_lengths[n][destination] for n in station_nodes)
