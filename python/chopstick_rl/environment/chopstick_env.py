"""Gymnasium-style wrapper around Unity (or the local mock bridge)."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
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
OBSERVATION_SANITY_LOW = -100.0
OBSERVATION_SANITY_HIGH = 100.0
EXPECTED_OBSERVATION_VERSION = 2
REQUIRED_INFO_NUMERIC_KEYS: tuple[str, ...] = (
    "position_error",
    "relative_velocity",
    "orientation_error",
    "fuel_used",
    "reward_progress",
    "reward_alignment",
    "reward_orientation",
    "reward_velocity",
    "reward_angular",
    "reward_fuel",
    "reward_time",
    "reward_terminal",
    "episode_reward",
)
REQUIRED_INFO_KEYS: tuple[str, ...] = (
    "observation_version",
    "catch_success",
    "termination_reason",
    *REQUIRED_INFO_NUMERIC_KEYS,
)


class EnvironmentProtocolError(RuntimeError):
    """Raised when a bridge returns a malformed environment response."""

    def __init__(self, field: str, expected: str, value: Any = None) -> None:
        self.field = field
        self.expected = expected
        self.value = value
        super().__init__(
            f"invalid response field {field!r}: expected {expected}, "
            f"got {value!r} ({type(value).__name__})"
        )


def _is_bool(value: Any) -> bool:
    return isinstance(value, (bool, np.bool_))


def _is_int(value: Any) -> bool:
    return isinstance(value, (int, np.integer)) and not _is_bool(value)


def _is_real_number(value: Any) -> bool:
    return isinstance(value, (int, float, np.integer, np.floating)) and not _is_bool(value)


def _validate_bool(field: str, value: Any) -> bool:
    if not _is_bool(value):
        raise EnvironmentProtocolError(field, "bool", value)
    return bool(value)


def _validate_finite_real(field: str, value: Any) -> float:
    if not _is_real_number(value):
        raise EnvironmentProtocolError(field, "finite real number", value)
    try:
        numeric = float(value)
    except OverflowError as exc:
        raise EnvironmentProtocolError(field, "finite real number", value) from exc
    if not math.isfinite(numeric):
        raise EnvironmentProtocolError(field, "finite real number", value)
    return numeric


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

    metadata: ClassVar[dict[str, Any]] = {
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
            low=OBSERVATION_SANITY_LOW,
            high=OBSERVATION_SANITY_HIGH,
            shape=(OBSERVATION_SIZE,),
            dtype=np.float32,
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
        observation, _, _, _, info = self._validate(response, require_step_fields=False)
        self._last_observation = observation.copy()
        return observation, info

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
        observation, reward, terminated, truncated, info = self._validate(
            response, require_step_fields=True
        )
        assert reward is not None and terminated is not None and truncated is not None
        self._last_observation = observation.copy()
        return observation, reward, terminated, truncated, info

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
    def _validate_observation(raw: Any) -> np.ndarray:
        if isinstance(raw, np.ndarray):
            if raw.ndim != 1 or raw.shape != (OBSERVATION_SIZE,):
                raise EnvironmentProtocolError(
                    "observation",
                    f"1-D ndarray with shape ({OBSERVATION_SIZE},)",
                    raw,
                )
            if raw.dtype.kind not in ("i", "u", "f"):
                raise EnvironmentProtocolError(
                    "observation",
                    f"numeric (int/uint/float) ndarray dtype (got {raw.dtype})",
                    raw,
                )
            values = raw.astype(np.float64, copy=False)
        elif isinstance(raw, Sequence) and not isinstance(raw, (str, bytes, bytearray)):
            if len(raw) != OBSERVATION_SIZE:
                raise EnvironmentProtocolError(
                    "observation",
                    f"1-D sequence of length {OBSERVATION_SIZE}",
                    raw,
                )
            floats: list[float] = []
            for index, item in enumerate(raw):
                if not _is_real_number(item):
                    raise EnvironmentProtocolError(
                        "observation",
                        f"real numeric elements (invalid element at index {index})",
                        item,
                    )
                try:
                    floats.append(float(item))
                except OverflowError as exc:
                    raise EnvironmentProtocolError(
                        "observation",
                        f"finite values within [{OBSERVATION_SANITY_LOW}, "
                        f"{OBSERVATION_SANITY_HIGH}] (overflow at index {index})",
                        item,
                    ) from exc
            values = np.asarray(floats, dtype=np.float64)
        else:
            raise EnvironmentProtocolError(
                "observation",
                f"1-D numeric sequence or ndarray of length {OBSERVATION_SIZE}",
                raw,
            )

        non_finite = np.flatnonzero(~np.isfinite(values))
        if non_finite.size > 0:
            index = int(non_finite[0])
            raise EnvironmentProtocolError(
                "observation",
                f"all finite numeric values (non-finite value at index {index})",
                float(values[index]),
            )

        out_of_range = np.flatnonzero(
            (values < OBSERVATION_SANITY_LOW) | (values > OBSERVATION_SANITY_HIGH)
        )
        if out_of_range.size > 0:
            index = int(out_of_range[0])
            raise EnvironmentProtocolError(
                "observation",
                f"values within [{OBSERVATION_SANITY_LOW}, {OBSERVATION_SANITY_HIGH}] "
                f"(out of range at index {index})",
                float(values[index]),
            )

        observation = values.astype(np.float32, copy=True)
        non_finite32 = np.flatnonzero(~np.isfinite(observation))
        if non_finite32.size > 0:
            index = int(non_finite32[0])
            raise EnvironmentProtocolError(
                "observation",
                f"all finite float32 values (overflow at index {index})",
                float(values[index]),
            )

        out_of_range32 = np.flatnonzero(
            (observation < OBSERVATION_SANITY_LOW) | (observation > OBSERVATION_SANITY_HIGH)
        )
        if out_of_range32.size > 0:
            index = int(out_of_range32[0])
            raise EnvironmentProtocolError(
                "observation",
                f"float32 values within [{OBSERVATION_SANITY_LOW}, {OBSERVATION_SANITY_HIGH}] "
                f"(out of range at index {index})",
                float(observation[index]),
            )
        return observation

    @staticmethod
    def _validate_info(raw: Any) -> dict[str, Any]:
        if not isinstance(raw, Mapping):
            raise EnvironmentProtocolError("info", "mapping with required diagnostic keys", raw)
        for key in REQUIRED_INFO_KEYS:
            if key not in raw:
                raise EnvironmentProtocolError(f"info.{key}", "required key to be present", None)

        version = raw["observation_version"]
        if not _is_int(version) or int(version) != EXPECTED_OBSERVATION_VERSION:
            raise EnvironmentProtocolError(
                "info.observation_version",
                f"integer equal to {EXPECTED_OBSERVATION_VERSION}",
                version,
            )

        _validate_bool("info.catch_success", raw["catch_success"])

        reason = raw["termination_reason"]
        if not isinstance(reason, str):
            raise EnvironmentProtocolError("info.termination_reason", "str", reason)

        for key in REQUIRED_INFO_NUMERIC_KEYS:
            _validate_finite_real(f"info.{key}", raw[key])

        return dict(raw)

    @classmethod
    def _validate(
        cls, response: Any, *, require_step_fields: bool = False
    ) -> tuple[np.ndarray, float | None, bool | None, bool | None, dict[str, Any]]:
        if not isinstance(response, Mapping):
            raise EnvironmentProtocolError("response", "mapping", response)
        if "observation" not in response:
            raise EnvironmentProtocolError("observation", "required key to be present", None)
        observation = cls._validate_observation(response["observation"])

        reward: float | None = None
        terminated: bool | None = None
        truncated: bool | None = None
        if require_step_fields:
            if "reward" not in response:
                raise EnvironmentProtocolError("reward", "required key to be present", None)
            reward = _validate_finite_real("reward", response["reward"])
            if "terminated" not in response:
                raise EnvironmentProtocolError("terminated", "required key to be present", None)
            terminated = _validate_bool("terminated", response["terminated"])
            if "truncated" not in response:
                raise EnvironmentProtocolError("truncated", "required key to be present", None)
            truncated = _validate_bool("truncated", response["truncated"])

        if "info" not in response:
            raise EnvironmentProtocolError("info", "required key to be present", None)
        info = cls._validate_info(response["info"])
        return observation, reward, terminated, truncated, info
