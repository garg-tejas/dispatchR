"""Greedy emergency dispatch policy for DispatchR.

Provides a fast, deterministic heuristic dispatcher that can be used as:
- A baseline for evaluation
- A reference policy for cache replay
- An exploration fallback during training
"""

from typing import Any, Dict

from .city_graph import CityGraph

# Singleton city graph for fast distance lookups
_CITY_GRAPH = CityGraph()


def greedy_action(obs: Dict[str, Any]) -> Dict[str, Any]:
    """Greedy dispatch: closest idle unit to highest-priority pending call.

    Priority ordering: cardiac > trauma > fire.
    Uses graph travel time (not Manhattan distance) for correctness.

    Returns:
        DispatchAction dict. Returns hold() when no pending calls or no idle units.
    """
    active_calls = obs.get("active_calls", [])
    unit_statuses = obs.get("unit_statuses", [])

    if not active_calls:
        return {"action_type": "hold"}

    # Priority mapping: higher number = more urgent
    priority = {"cardiac": 3, "trauma": 2, "fire": 1}

    pending = [c for c in active_calls if c.get("assigned_unit") is None]
    if not pending:
        return {"action_type": "hold"}

    idle = [u for u in unit_statuses if u.get("last_known_status") == "idle"]
    if not idle:
        return {"action_type": "hold"}

    # Greedy assignment: for each call (in priority order), find closest idle unit
    best_action = None
    best_score = -float("inf")

    for call in pending:
        call_priority = priority.get(call.get("reported_type", "trauma"), 1)
        for unit in idle:
            unit_loc = unit.get("last_known_location", 0)
            call_loc = call["location"]
            travel_time = _CITY_GRAPH.travel_time(unit_loc, call_loc)

            # Score: high priority wins; tie-break by shorter travel time
            # Priority dominates: cardiac at 10min beats trauma at 2min
            score = call_priority * 1000 - travel_time

            if score > best_score:
                best_score = score
                best_action = {
                    "action_type": "dispatch",
                    "unit_id": unit["unit_id"],
                    "call_id": call["call_id"],
                }

    return best_action if best_action else {"action_type": "hold"}
