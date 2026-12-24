"""OpenEnv-facing wrapper around the dispatch simulator.

``DispatcherEnvironment`` speaks plain dicts, which keeps training and analysis
code simple. OpenEnv's HTTP/WebSocket server needs typed ``Action`` and
``Observation`` models, so this adapter converts at the boundary.
"""

from typing import Any, Optional

from openenv.core import Environment
from openenv.core.env_server.types import State

try:
    from ..models import DispatchAction, DispatchObservation
except ImportError:
    from models import DispatchAction, DispatchObservation

from .dispatcher_environment import DispatcherEnvironment


class OpenEnvDispatcher(Environment):
    """Typed OpenEnv environment backed by a private ``DispatcherEnvironment``."""

    SUPPORTS_CONCURRENT_SESSIONS: bool = True

    def __init__(self) -> None:
        super().__init__()
        self._env = DispatcherEnvironment()
        self._started = False

    def reset(
        self,
        seed: Optional[int] = None,
        episode_id: Optional[str] = None,
        difficulty: str = "learning",
        **kwargs: Any,
    ) -> DispatchObservation:
        if seed is not None:
            self._env.reseed(seed)
        obs = self._env.reset(difficulty=difficulty)
        if episode_id is not None:
            self._env.state.episode_id = episode_id
        self._started = True
        return DispatchObservation(**obs)

    def step(
        self,
        action: DispatchAction,
        timeout_s: Optional[float] = None,
        **kwargs: Any,
    ) -> DispatchObservation:
        # Plain HTTP /step gets a fresh environment per request, so start an
        # episode if the caller has not. Use the WebSocket API for full episodes.
        if not self._started:
            self.reset()
        payload = action.model_dump(exclude={"metadata"}, exclude_none=True)
        return DispatchObservation(**self._env.step(payload))

    @property
    def state(self) -> State:
        return self._env.state
