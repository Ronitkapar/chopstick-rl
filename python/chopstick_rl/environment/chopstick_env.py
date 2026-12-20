"""Gymnasium-style wrapper around Unity (or the local mock bridge)."""

from __future__ import annotations

from typing import Any, ClassVar

import gymnasium as gym
import numpy as np

from chopstick_rl.environment.mock_unity import MockUnityBridge
from chopstick_rl.environment.unity_bridge import (
    ACTION_SIZE,
    OBSERVATION_SIZE,
    BridgeConfig,
    UnityBridge,
)

DISCRETE_ACTIONS = 3**ACTION_SIZE


def decode_discrete_action(index: int) -> np.ndarray:
    """Decode the 3^8 action grid into the eight physical control values."""
    if not 0 <= index < DISCRETE_ACTIONS:
        raise ValueError(f"discrete action must be in [0, {DISCRETE_ACTIONS})")
    digits = []
    remaining = int(index)
    for _ in range(ACTION_SIZE):
        digits.append(remaining % 3)
        remaining //= 3
    throttle = [0.0, 0.5, 1.0][digits[0]]
    axes = [-1.0, 0.0, 1.0]
    return np.array([throttle, *(axes[d] for d in digits[1:])], dtype=np.float32)


class ChopstickEnv(gym.Env):
    """One episode of the shared booster-catching task.

    The environment is a thin policy-agnostic wrapper around Unity.  ``render``
    is a Gymnasium compatibility hook: the human-rendered view is the Unity
    application window, not a Python framebuffer.
    """

    # gym.Env types metadata as an instance var; ClassVar satisfies RUF012.
    metadata: ClassVar[dict[str, Any]] = {  # type: ignore[misc]
        "render_modes": ["human"],
        "render_fps": 100,
    }
    supported_reset_options: ClassVar[tuple[str, ...]] = ()

    def __init__(
        self,
        *,
        config: dict[str, Any] | None = None,
        use_unity: bool = True,
        bridge: Any | None = None,
        render_mode: str | None = None,
    ) -> None:
        super().__init__()
        self.config = config or {}
        environment = self.config.get("environment", {})
        self.control_mode = environment.get("control_mode", "continuous")
        self.observation_mode = environment.get("observation_mode", "numerical")
        if self.observation_mode != "numerical":
            raise ValueError(
                "only observation_mode='numerical' is implemented; "
                f"got {self.observation_mode!r}"
            )
        if render_mode is not None and render_mode not in self.metadata["render_modes"]:
            raise ValueError(
                f"unsupported render_mode {render_mode!r}; "
                f"choose from {self.metadata['render_modes']} or None"
            )
        self.render_mode = render_mode
        self._last_observation: np.ndarray | None = None

        self.observation_space = gym.spaces.Box(
            low=-10.0, high=10.0, shape=(OBSERVATION_SIZE,), dtype=np.float32
        )
        if self.control_mode == "discrete":
            self.action_space = gym.spaces.Discrete(DISCRETE_ACTIONS)
        elif self.control_mode == "continuous":
            self.action_space = gym.spaces.Box(
                low=np.array([0.0] + [-1.0] * (ACTION_SIZE - 1), dtype=np.float32),
                high=np.ones(ACTION_SIZE, dtype=np.float32),
                dtype=np.float32,
            )
        else:
            raise ValueError(f"unknown control mode: {self.control_mode}")

        if bridge is not None:
            self.bridge = bridge
        elif use_unity:
            self.bridge = UnityBridge(
                BridgeConfig(
                    host=environment.get("unity_host", "127.0.0.1"),
                    port=int(environment.get("unity_port", 55001)),
                )
            )
        else:
            self.bridge = MockUnityBridge()

    def reset(
        self, *, seed: int | None = None, options: dict[str, Any] | None = None
    ) -> tuple[np.ndarray, dict[str, Any]]:
        """Start a new episode with a reproducible seed.

        ``options`` is part of the Gymnasium contract.  No per-episode overrides
        are implemented yet, so only an empty mapping is accepted; unknown keys
        fail loudly rather than being silently ignored.
        """
        if options is not None and not isinstance(options, dict):
            raise TypeError("options must be a mapping or None")
        options = options or {}
        unknown = sorted(set(options) - set(self.supported_reset_options))
        if unknown:
            raise ValueError(
                f"unsupported reset options: {unknown}; "
                "this environment currently accepts no per-episode overrides"
            )
        super().reset(seed=seed)
        chosen_seed = seed if seed is not None else int(self.np_random.integers(0, 2**31 - 1))
        response = self.bridge.reset(chosen_seed)
        self._validate(response)
        observation = self._observation(response)
        self._last_observation = observation.copy()
        return observation, dict(response["info"])

    def step(
        self, action: np.ndarray | list[float] | int
    ) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        """Apply one action and return the Gymnasium 5-tuple."""
        if isinstance(self.action_space, gym.spaces.Discrete):
            if not isinstance(action, (int, np.integer)):
                raise TypeError("discrete control requires an integer action index")
            physical = decode_discrete_action(int(action))
        else:
            physical = np.asarray(action, dtype=np.float32).reshape(-1)
            if physical.shape != (ACTION_SIZE,):
                raise ValueError(f"action must have shape ({ACTION_SIZE},)")
            if not np.all(np.isfinite(physical)):
                raise ValueError("action contains a non-finite value")
            if not self.action_space.contains(physical):
                raise ValueError(
                    "action is outside the continuous action space; "
                    "throttle must be in [0, 1] and the other channels in [-1, 1]"
                )
        response = self.bridge.step([float(value) for value in physical])
        self._validate(response)
        observation = self._observation(response)
        self._last_observation = observation.copy()
        return (
            observation,
            float(response["reward"]),
            bool(response["terminated"]),
            bool(response["truncated"]),
            dict(response["info"]),
        )

    def get_observation(self) -> np.ndarray:
        """Return a copy of the most recent observation without stepping."""
        if self._last_observation is None:
            raise RuntimeError("reset() must be called before get_observation()")
        return self._last_observation.copy()

    def render(self) -> None:
        """Compatibility hook for Gymnasium's rendering API.

        Returns ``None`` because human rendering is owned by the Unity window.
        This method exists so wrappers and tools can call the standard API
        without pretending Python produces frames.
        """
        if self.render_mode not in (None, "human"):
            raise ValueError(
                f"unsupported render_mode {self.render_mode!r}; "
                f"choose from {self.metadata['render_modes']} or None"
            )

    def close(self) -> None:
        """Close the underlying bridge if it owns a socket."""
        if hasattr(self.bridge, "close"):
            self.bridge.close()

    @staticmethod
    def _observation(response: dict[str, Any]) -> np.ndarray:
        return np.asarray(response["observation"], dtype=np.float32)

    @staticmethod
    def _validate(response: dict[str, Any]) -> None:
        if "observation" not in response or len(response["observation"]) != OBSERVATION_SIZE:
            raise RuntimeError("bridge returned an invalid observation")
