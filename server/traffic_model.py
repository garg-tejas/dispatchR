"""Road disruptions shown to the agent. Travel times live in ``CityGraph``."""

from typing import List, Tuple


class TrafficModel:
    """Keeps the list of active disruptions for the observation."""

    def __init__(self) -> None:
        self.active_accidents: List[Tuple[int, int, float]] = []  # (u, v, multiplier)

    def add_accident(self, u: int, v: int, multiplier: float = 2.0) -> None:
        self.active_accidents.append((u, v, multiplier))

    def clear_accidents(self) -> None:
        self.active_accidents.clear()

    def get_alerts(self) -> List[str]:
        return [f"Accident on edge {u}-{v}: travel time x{m}" for u, v, m in self.active_accidents]
