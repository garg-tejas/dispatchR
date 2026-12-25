"""DispatchR Environment Client."""

from typing import Dict

from openenv.core import EnvClient
from openenv.core.client_types import StepResult
from openenv.core.env_server.types import State

from models import DispatchAction, DispatchObservation


class EmergencyDispatcherClient(EnvClient[DispatchAction, DispatchObservation, State]):
    """Client for the DispatchR Dispatcher Environment.

    Inherits ``from_hub()``, ``reset()``, ``step()``, and ``close()``
    from :class:`EnvClient`.  Only the payload parsers need to be
    overridden for DispatchR-specific types.
    """

    def _step_payload(self, action: DispatchAction) -> Dict:
        return action.model_dump(exclude={"metadata"})

    def _parse_result(self, payload: Dict) -> StepResult[DispatchObservation]:
        observation = DispatchObservation(
            **payload["observation"], done=payload["done"], reward=payload["reward"]
        )
        return StepResult(
            observation=observation,
            reward=payload["reward"],
            done=payload["done"],
        )

    def _parse_state(self, payload: Dict) -> State:
        return State(
            episode_id=payload.get("episode_id"),
            step_count=payload.get("step_count", 0),
        )
