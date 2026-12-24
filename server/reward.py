"""Episode reward for the DispatchR environment."""

from typing import Any, Dict, List

RESPONSE_WEIGHT = 0.50
FATALITY_WEIGHT = 0.30
COVERAGE_WEIGHT = 0.20
FATALITY_COST = 0.5  # subtracted from the fatality component per death


class RewardComputer:
    """Score an episode on response time, fatalities and coverage."""

    def __init__(self, city_graph):
        self.city_graph = city_graph

    def compute_episode_reward(
        self,
        calls: List[Dict[str, Any]],
        station_nodes: List[int],
        coverage_score: float,
    ) -> Dict[str, Any]:
        """Score the finished episode.

        False alarms and ghost calls are ignored. A call nobody has reached yet
        but whose deadline is still open when the shift ends is left out: its
        outcome is unknown, so it earns no credit either way.
        """
        response_scores: List[float] = []
        fatalities = 0

        for call in calls:
            if call.get("is_false_alarm") or call.get("is_ghost"):
                continue
            if call.get("fatality"):
                fatalities += 1
                response_scores.append(0.0)
                continue
            if call.get("time_arrived") is None:
                continue
            actual = max(1.0, call["time_arrived"] - call["time_received"])
            reference = max(1.0, self.city_graph.reference_time(station_nodes, call["location"]))
            response_scores.append(min(1.0, reference / actual))

        response = sum(response_scores) / len(response_scores) if response_scores else 1.0
        fatality_component = 1.0 - FATALITY_COST * fatalities
        reward = (
            RESPONSE_WEIGHT * response
            + FATALITY_WEIGHT * fatality_component
            + COVERAGE_WEIGHT * coverage_score
        )
        return {
            "episode_reward": reward,
            "response_score": response,
            "fatality_component": fatality_component,
            "coverage_score": coverage_score,
            "fatalities": fatalities,
        }
