"""Unit tests for ChopstickEnv bridge response validation."""

from __future__ import annotations

from types import MappingProxyType
from typing import Any

import chopstick
import numpy as np
import pytest
from chopstick_rl.environment import (
    EnvironmentProtocolError as EnvPackageProtocolError,
)
from chopstick_rl.environment.chopstick_env import (
    EXPECTED_OBSERVATION_VERSION,
    OBSERVATION_SANITY_HIGH,
    OBSERVATION_SANITY_LOW,
    OBSERVATION_SIZE,
    ChopstickEnv,
    EnvironmentProtocolError,
)

VALID_ACTION = [0.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]

REQUIRED_NUMERIC_INFO_KEYS: tuple[str, ...] = (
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
    *REQUIRED_NUMERIC_INFO_KEYS,
)


class FakeBridge:
    """Minimal scripted bridge injected into ChopstickEnv for unit tests."""

    def __init__(
        self,
        *,
        reset_response: Any = None,
        step_response: Any = None,
    ) -> None:
        self._reset_response = reset_response
        self._step_response = step_response

    def reset(self, seed: int) -> Any:
        _ = seed
        return self._reset_response

    def step(self, action: list[float]) -> Any:
        _ = action
        return self._step_response

    def close(self) -> None:
        pass


def make_valid_info(**overrides: Any) -> dict[str, Any]:
    """Return a valid info payload satisfying all 16 required contract keys."""
    info: dict[str, Any] = {
        "observation_version": EXPECTED_OBSERVATION_VERSION,
        "catch_success": False,
        "termination_reason": "",
        "position_error": 1.25,
        "relative_velocity": 0.5,
        "orientation_error": 0.1,
        "fuel_used": 0.02,
        "reward_progress": 0.3,
        "reward_alignment": 0.2,
        "reward_orientation": 0.1,
        "reward_velocity": -0.05,
        "reward_angular": -0.01,
        "reward_fuel": -0.02,
        "reward_time": -0.01,
        "reward_terminal": 0.0,
        "episode_reward": 0.51,
    }
    info.update(overrides)
    return info


def make_valid_observation(value: float = 0.0) -> list[float]:
    """Return a valid 36-element observation list."""
    return [value] * OBSERVATION_SIZE


def make_valid_reset_response(**overrides: Any) -> dict[str, Any]:
    """Return a valid reset response (omitting step-only fields)."""
    response: dict[str, Any] = {
        "observation": make_valid_observation(),
        "info": make_valid_info(),
    }
    response.update(overrides)
    return response


def make_valid_step_response(**overrides: Any) -> dict[str, Any]:
    """Return a valid step response."""
    response: dict[str, Any] = {
        "observation": make_valid_observation(0.25),
        "reward": 0.51,
        "terminated": False,
        "truncated": False,
        "info": make_valid_info(),
    }
    response.update(overrides)
    return response


def _invoke_with_response(method: str, response: Any) -> None:
    if method == "reset":
        env = ChopstickEnv(bridge=FakeBridge(reset_response=response))
        env.reset(seed=7)
        return
    if method == "step":
        env = ChopstickEnv(
            bridge=FakeBridge(
                reset_response=make_valid_reset_response(),
                step_response=response,
            )
        )
        env.reset(seed=7)
        env.step(VALID_ACTION)
        return
    raise AssertionError(f"unexpected method: {method}")


def _assert_protocol_error(
    exc: EnvironmentProtocolError,
    *,
    expected_field: str,
    expected_any_of: tuple[str, ...] = (),
) -> None:
    assert isinstance(exc, RuntimeError)
    assert exc.field == expected_field
    assert isinstance(exc.expected, str) and exc.expected.strip()
    assert hasattr(exc, "value")
    message = str(exc)
    assert expected_field in message
    assert exc.expected in message
    if expected_any_of:
        lowered = message.lower()
        assert any(token in lowered for token in expected_any_of), (
            f"expected one of {expected_any_of!r} in error message: {message!r}"
        )


def test_public_exports_and_constants() -> None:
    """EnvironmentProtocolError and sanity-bound constants match the public contract."""
    assert chopstick.EnvironmentProtocolError is EnvironmentProtocolError
    assert EnvPackageProtocolError is EnvironmentProtocolError
    assert issubclass(EnvironmentProtocolError, RuntimeError)

    exc = EnvironmentProtocolError(
        field="reward",
        expected="finite real number (not bool)",
        value="bad",
    )
    assert exc.field == "reward"
    assert exc.expected == "finite real number (not bool)"
    assert exc.value == "bad"
    assert "reward" in str(exc)
    assert "finite real number (not bool)" in str(exc)
    assert "bad" in str(exc)

    assert OBSERVATION_SIZE == 36
    assert OBSERVATION_SANITY_LOW == -100.0
    assert OBSERVATION_SANITY_HIGH == 100.0
    assert EXPECTED_OBSERVATION_VERSION == 2

    env = ChopstickEnv(bridge=FakeBridge(reset_response=make_valid_reset_response()))
    assert env.observation_space.shape == (36,)
    assert env.observation_space.dtype == np.float32
    assert np.all(env.observation_space.low == np.float32(-100.0))
    assert np.all(env.observation_space.high == np.float32(100.0))


def test_valid_reset_and_step_baseline() -> None:
    """Valid reset() and step() responses pass validation and preserve extra info keys."""
    boundary_obs = [
        OBSERVATION_SANITY_LOW if i % 2 == 0 else OBSERVATION_SANITY_HIGH
        for i in range(OBSERVATION_SIZE)
    ]
    reset_info = make_valid_info(extra_diag="reset_extra", step_counter=0)
    step_info = make_valid_info(
        catch_success=np.bool_(True),
        observation_version=np.int64(2),
        position_error=np.float32(0.05),
        episode_reward=np.int64(10),
        custom_metric={"stage": "catch"},
    )
    reset_response = MappingProxyType(
        {
            "observation": boundary_obs,
            "info": MappingProxyType(reset_info),
        }
    )
    step_response = MappingProxyType(
        {
            "observation": np.linspace(
                OBSERVATION_SANITY_LOW,
                OBSERVATION_SANITY_HIGH,
                OBSERVATION_SIZE,
                dtype=np.float32,
            ),
            "reward": np.float32(1.25),
            "terminated": np.bool_(True),
            "truncated": np.bool_(False),
            "info": MappingProxyType(step_info),
        }
    )

    env = ChopstickEnv(
        bridge=FakeBridge(reset_response=reset_response, step_response=step_response)
    )
    obs, info = env.reset(seed=42)
    assert obs.shape == (OBSERVATION_SIZE,)
    assert obs.dtype == np.float32
    assert env.observation_space.contains(obs)
    assert obs[0] == pytest.approx(OBSERVATION_SANITY_LOW)
    assert obs[1] == pytest.approx(OBSERVATION_SANITY_HIGH)
    assert info["extra_diag"] == "reset_extra"
    assert info["step_counter"] == 0

    next_obs, reward, terminated, truncated, next_info = env.step(VALID_ACTION)
    assert next_obs.shape == (OBSERVATION_SIZE,)
    assert next_obs.dtype == np.float32
    assert env.observation_space.contains(next_obs)
    assert type(reward) is float
    assert reward == pytest.approx(1.25)
    assert type(terminated) is bool and terminated is True
    assert type(truncated) is bool and truncated is False
    assert next_info["custom_metric"] == {"stage": "catch"}


@pytest.mark.parametrize("method", ["reset", "step"])
@pytest.mark.parametrize(
    "bad_response",
    [None, [], [0.0] * OBSERVATION_SIZE, "{}", 42],
    ids=["none", "empty-list", "list", "str", "int"],
)
def test_non_mapping_response_rejected(method: str, bad_response: Any) -> None:
    """Non-mapping responses are rejected on both reset() and step()."""
    with pytest.raises(EnvironmentProtocolError) as exc_info:
        _invoke_with_response(method, bad_response)
    _assert_protocol_error(
        exc_info.value,
        expected_field="response",
        expected_any_of=("mapping", "dict"),
    )


@pytest.mark.parametrize("method", ["reset", "step"])
def test_missing_observation_rejected(method: str) -> None:
    """Responses missing the observation key are rejected on reset() and step()."""
    response = make_valid_reset_response() if method == "reset" else make_valid_step_response()
    del response["observation"]
    with pytest.raises(EnvironmentProtocolError) as exc_info:
        _invoke_with_response(method, response)
    _assert_protocol_error(
        exc_info.value,
        expected_field="observation",
        expected_any_of=("present", "missing", "required", "36", "sequence", "array"),
    )


@pytest.mark.parametrize("method", ["reset", "step"])
@pytest.mark.parametrize(
    ("bad_observation", "expected_hints"),
    [
        pytest.param(None, ("36", "sequence", "array", "1-d", "1d", "shape"), id="none"),
        pytest.param("0" * 36, ("36", "sequence", "array", "numeric", "str"), id="str-36"),
        pytest.param(b"0" * 36, ("36", "sequence", "array", "numeric", "bytes"), id="bytes-36"),
        pytest.param(
            bytearray(b"0" * 36),
            ("36", "sequence", "array", "numeric", "bytearray"),
            id="bytearray-36",
        ),
        pytest.param(
            {str(i): 0.0 for i in range(36)},
            ("36", "sequence", "array", "1-d", "1d", "shape"),
            id="dict-36",
        ),
        pytest.param([0.0] * 35, ("36", "shape", "length"), id="len-35"),
        pytest.param([0.0] * 37, ("36", "shape", "length"), id="len-37"),
        pytest.param(0.0, ("36", "shape", "1-d", "1d", "sequence", "array"), id="scalar-float"),
        pytest.param(
            np.array(0.0, dtype=np.float32),
            ("36", "shape", "1-d", "1d"),
            id="ndarray-0d",
        ),
        pytest.param([[0.0] * 36], ("36", "shape", "1-d", "1d"), id="list-2d-1x36"),
        pytest.param(
            [[0.0] for _ in range(36)],
            ("36", "shape", "1-d", "1d", "numeric", "real"),
            id="list-2d-36x1",
        ),
        pytest.param(
            np.zeros((1, 36), dtype=np.float32),
            ("36", "shape", "1-d", "1d"),
            id="ndarray-2d-1x36",
        ),
        pytest.param(
            np.zeros((36, 1), dtype=np.float32),
            ("36", "shape", "1-d", "1d"),
            id="ndarray-2d-36x1",
        ),
        pytest.param([True] + [0.0] * 35, ("bool", "numeric", "real", "float"), id="bool-elem"),
        pytest.param(
            [False] + [0.0] * 35, ("bool", "numeric", "real", "float"), id="bool-elem-false"
        ),
        pytest.param(
            np.zeros(36, dtype=bool), ("bool", "numeric", "real", "float"), id="bool-ndarray"
        ),
        pytest.param(["1.5"] + [0.0] * 35, ("numeric", "real", "float", "number"), id="str-num"),
        pytest.param(["abc"] + [0.0] * 35, ("numeric", "real", "float", "number"), id="str-alpha"),
        pytest.param([None] + [0.0] * 35, ("numeric", "real", "float", "number"), id="none-elem"),
        pytest.param(
            [1 + 2j] + [0.0] * 35, ("complex", "numeric", "real", "float"), id="complex-elem"
        ),
        pytest.param(
            np.zeros(36, dtype=np.complex64),
            ("complex", "numeric", "real", "float"),
            id="complex-ndarray",
        ),
        pytest.param(
            np.array([0.0] * 35 + ["x"], dtype=object),
            ("numeric", "real", "float", "object"),
            id="object-ndarray-str",
        ),
        pytest.param(
            np.array([True] + [0.0] * 35, dtype=object),
            ("bool", "numeric", "real", "float", "object"),
            id="object-ndarray-bool",
        ),
        pytest.param(
            np.array([0.0] * 36, dtype=object),
            ("numeric", "real", "float", "object"),
            id="object-ndarray-floats",
        ),
        pytest.param([float("nan")] + [0.0] * 35, ("finite", "nan"), id="nan"),
        pytest.param([float("inf")] + [0.0] * 35, ("finite", "inf"), id="pos-inf"),
        pytest.param([float("-inf")] + [0.0] * 35, ("finite", "inf"), id="neg-inf"),
        pytest.param(
            [100.001] + [0.0] * 35, ("100", "range", "bound", "[-100"), id="above-high-eps"
        ),
        pytest.param(
            [-100.001] + [0.0] * 35, ("100", "range", "bound", "[-100"), id="below-low-eps"
        ),
        pytest.param([1e6] + [0.0] * 35, ("100", "range", "bound", "[-100"), id="above-high-1e6"),
        pytest.param([-1e6] + [0.0] * 35, ("100", "range", "bound", "[-100"), id="below-low-1e6"),
        pytest.param(
            [1e40] + [0.0] * 35,
            ("finite", "100", "range", "bound", "[-100"),
            id="float32-overflow-1e40",
        ),
        pytest.param(
            [1e309] + [0.0] * 35,
            ("finite", "inf", "100", "range"),
            id="float64-overflow-1e309",
        ),
        pytest.param(
            [10**400] + [0.0] * 35,
            ("finite", "overflow", "100", "range"),
            id="int-overflow-10e400",
        ),
    ],
)
def test_malformed_observation_rejected(
    method: str, bad_observation: Any, expected_hints: tuple[str, ...]
) -> None:
    """Malformed, non-finite, and out-of-range observations are rejected (never clipped)."""
    response = (
        make_valid_reset_response(observation=bad_observation)
        if method == "reset"
        else make_valid_step_response(observation=bad_observation)
    )
    with pytest.raises(EnvironmentProtocolError) as exc_info:
        _invoke_with_response(method, response)
    _assert_protocol_error(
        exc_info.value,
        expected_field="observation",
        expected_any_of=expected_hints,
    )


def test_missing_reward_on_step_rejected() -> None:
    """step() rejects a response missing the reward key."""
    response = make_valid_step_response()
    del response["reward"]
    with pytest.raises(EnvironmentProtocolError) as exc_info:
        _invoke_with_response("step", response)
    _assert_protocol_error(
        exc_info.value,
        expected_field="reward",
        expected_any_of=("present", "missing", "required", "finite", "real", "float"),
    )


@pytest.mark.parametrize(
    "bad_reward",
    [
        pytest.param(None, id="none"),
        pytest.param(True, id="bool-true"),
        pytest.param(False, id="bool-false"),
        pytest.param(np.bool_(True), id="np-bool-true"),
        pytest.param(np.bool_(False), id="np-bool-false"),
        pytest.param("1.5", id="str-num"),
        pytest.param(float("nan"), id="nan"),
        pytest.param(float("inf"), id="pos-inf"),
        pytest.param(float("-inf"), id="neg-inf"),
        pytest.param(1 + 0j, id="complex"),
    ],
)
def test_malformed_reward_on_step_rejected(bad_reward: Any) -> None:
    """step() rejects non-numeric, boolean, complex, and non-finite rewards."""
    response = make_valid_step_response(reward=bad_reward)
    with pytest.raises(EnvironmentProtocolError) as exc_info:
        _invoke_with_response("step", response)
    _assert_protocol_error(
        exc_info.value,
        expected_field="reward",
        expected_any_of=("finite", "real", "float", "number", "bool"),
    )


@pytest.mark.parametrize("flag_name", ["terminated", "truncated"])
def test_missing_terminal_flag_on_step_rejected(flag_name: str) -> None:
    """step() rejects a response missing terminated or truncated."""
    response = make_valid_step_response()
    del response[flag_name]
    with pytest.raises(EnvironmentProtocolError) as exc_info:
        _invoke_with_response("step", response)
    _assert_protocol_error(
        exc_info.value,
        expected_field=flag_name,
        expected_any_of=("present", "missing", "required", "bool"),
    )


@pytest.mark.parametrize("flag_name", ["terminated", "truncated"])
@pytest.mark.parametrize(
    "bad_flag",
    [
        pytest.param(None, id="none"),
        pytest.param(0, id="int-0"),
        pytest.param(1, id="int-1"),
        pytest.param("true", id="str-true"),
        pytest.param("false", id="str-false"),
        pytest.param(1.0, id="float-1"),
        pytest.param(np.int64(1), id="np-int64"),
    ],
)
def test_malformed_terminal_flag_on_step_rejected(flag_name: str, bad_flag: Any) -> None:
    """step() requires strict booleans for terminated and truncated."""
    response = make_valid_step_response(**{flag_name: bad_flag})
    with pytest.raises(EnvironmentProtocolError) as exc_info:
        _invoke_with_response("step", response)
    _assert_protocol_error(
        exc_info.value,
        expected_field=flag_name,
        expected_any_of=("bool",),
    )


@pytest.mark.parametrize("method", ["reset", "step"])
def test_missing_info_rejected(method: str) -> None:
    """Responses missing the info key are rejected on reset() and step()."""
    response = make_valid_reset_response() if method == "reset" else make_valid_step_response()
    del response["info"]
    with pytest.raises(EnvironmentProtocolError) as exc_info:
        _invoke_with_response(method, response)
    _assert_protocol_error(
        exc_info.value,
        expected_field="info",
        expected_any_of=("present", "missing", "required", "mapping", "dict"),
    )


@pytest.mark.parametrize("method", ["reset", "step"])
@pytest.mark.parametrize(
    "bad_info",
    [
        pytest.param(None, id="none"),
        pytest.param([("observation_version", 2)], id="list-of-pairs"),
        pytest.param("{}", id="str"),
        pytest.param(123, id="int"),
    ],
)
def test_non_mapping_info_rejected(method: str, bad_info: Any) -> None:
    """Non-mapping info payloads are rejected on reset() and step()."""
    response = (
        make_valid_reset_response(info=bad_info)
        if method == "reset"
        else make_valid_step_response(info=bad_info)
    )
    with pytest.raises(EnvironmentProtocolError) as exc_info:
        _invoke_with_response(method, response)
    _assert_protocol_error(
        exc_info.value,
        expected_field="info",
        expected_any_of=("mapping", "dict"),
    )


@pytest.mark.parametrize("method", ["reset", "step"])
@pytest.mark.parametrize("missing_key", REQUIRED_INFO_KEYS)
def test_missing_required_info_key_rejected(method: str, missing_key: str) -> None:
    """Missing any of the 16 required info keys is rejected on reset() and step()."""
    info = make_valid_info()
    del info[missing_key]
    response = (
        make_valid_reset_response(info=info)
        if method == "reset"
        else make_valid_step_response(info=info)
    )
    with pytest.raises(EnvironmentProtocolError) as exc_info:
        _invoke_with_response(method, response)
    _assert_protocol_error(
        exc_info.value,
        expected_field=f"info.{missing_key}",
        expected_any_of=("present", "missing", "required", "key"),
    )


@pytest.mark.parametrize("method", ["reset", "step"])
@pytest.mark.parametrize(
    "bad_version",
    [
        pytest.param(1, id="int-1"),
        pytest.param(3, id="int-3"),
        pytest.param(2.0, id="float-2"),
        pytest.param(True, id="bool-true"),
        pytest.param(np.bool_(True), id="np-bool-true"),
        pytest.param("2", id="str-2"),
        pytest.param(None, id="none"),
    ],
)
def test_invalid_observation_version_rejected(method: str, bad_version: Any) -> None:
    """info['observation_version'] must be strict int equal to 2."""
    info = make_valid_info(observation_version=bad_version)
    response = (
        make_valid_reset_response(info=info)
        if method == "reset"
        else make_valid_step_response(info=info)
    )
    with pytest.raises(EnvironmentProtocolError) as exc_info:
        _invoke_with_response(method, response)
    _assert_protocol_error(
        exc_info.value,
        expected_field="info.observation_version",
        expected_any_of=("2", "int"),
    )


@pytest.mark.parametrize("method", ["reset", "step"])
@pytest.mark.parametrize(
    "bad_catch_success",
    [
        pytest.param(1, id="int-1"),
        pytest.param(0, id="int-0"),
        pytest.param("true", id="str-true"),
        pytest.param(None, id="none"),
        pytest.param(1.0, id="float-1"),
    ],
)
def test_invalid_catch_success_rejected(method: str, bad_catch_success: Any) -> None:
    """info['catch_success'] must be a strict boolean."""
    info = make_valid_info(catch_success=bad_catch_success)
    response = (
        make_valid_reset_response(info=info)
        if method == "reset"
        else make_valid_step_response(info=info)
    )
    with pytest.raises(EnvironmentProtocolError) as exc_info:
        _invoke_with_response(method, response)
    _assert_protocol_error(
        exc_info.value,
        expected_field="info.catch_success",
        expected_any_of=("bool",),
    )


@pytest.mark.parametrize("method", ["reset", "step"])
@pytest.mark.parametrize(
    "bad_reason",
    [
        pytest.param(None, id="none"),
        pytest.param(123, id="int"),
        pytest.param(True, id="bool"),
        pytest.param(b"caught", id="bytes"),
    ],
)
def test_invalid_termination_reason_rejected(method: str, bad_reason: Any) -> None:
    """info['termination_reason'] must be a str."""
    info = make_valid_info(termination_reason=bad_reason)
    response = (
        make_valid_reset_response(info=info)
        if method == "reset"
        else make_valid_step_response(info=info)
    )
    with pytest.raises(EnvironmentProtocolError) as exc_info:
        _invoke_with_response(method, response)
    _assert_protocol_error(
        exc_info.value,
        expected_field="info.termination_reason",
        expected_any_of=("str", "string"),
    )


@pytest.mark.parametrize("method", ["reset", "step"])
@pytest.mark.parametrize("info_key", REQUIRED_NUMERIC_INFO_KEYS)
@pytest.mark.parametrize(
    "bad_value",
    [
        pytest.param(True, id="bool-true"),
        pytest.param(False, id="bool-false"),
        pytest.param(np.bool_(True), id="np-bool-true"),
        pytest.param("1.5", id="str"),
        pytest.param(None, id="none"),
        pytest.param(float("nan"), id="nan"),
        pytest.param(float("inf"), id="pos-inf"),
        pytest.param(float("-inf"), id="neg-inf"),
        pytest.param(1 + 2j, id="complex"),
    ],
)
def test_invalid_numeric_info_value_rejected(
    method: str, info_key: str, bad_value: Any
) -> None:
    """All 13 numeric info fields must be finite real numbers (not bool)."""
    info = make_valid_info(**{info_key: bad_value})
    response = (
        make_valid_reset_response(info=info)
        if method == "reset"
        else make_valid_step_response(info=info)
    )
    with pytest.raises(EnvironmentProtocolError) as exc_info:
        _invoke_with_response(method, response)
    _assert_protocol_error(
        exc_info.value,
        expected_field=f"info.{info_key}",
        expected_any_of=("finite", "real", "float", "number", "bool"),
    )


@pytest.mark.parametrize(
    "bad_step_response",
    [
        pytest.param(
            make_valid_step_response(observation=[200.0] * OBSERVATION_SIZE),
            id="out-of-range-observation",
        ),
        pytest.param(
            make_valid_step_response(reward=float("nan")),
            id="nan-reward",
        ),
        pytest.param(
            make_valid_step_response(terminated=1),
            id="int-terminated",
        ),
        pytest.param(
            make_valid_step_response(truncated="false"),
            id="str-truncated",
        ),
        pytest.param(
            make_valid_step_response(info=make_valid_info(position_error=float("inf"))),
            id="inf-info-field",
        ),
    ],
)
def test_failed_step_validation_does_not_corrupt_last_observation(
    bad_step_response: dict[str, Any],
) -> None:
    """A failing step() must leave env._last_observation untouched."""
    initial_obs = [float(i) * 0.5 for i in range(OBSERVATION_SIZE)]
    bridge = FakeBridge(
        reset_response=make_valid_reset_response(observation=initial_obs),
        step_response=bad_step_response,
    )
    env = ChopstickEnv(bridge=bridge)
    reset_obs, _ = env.reset(seed=99)

    with pytest.raises(EnvironmentProtocolError):
        env.step(VALID_ACTION)

    assert env._last_observation is not None
    np.testing.assert_array_equal(env._last_observation, reset_obs)
    np.testing.assert_array_equal(env.get_observation(), reset_obs)


def test_failed_reset_validation_does_not_corrupt_last_observation() -> None:
    """A failing reset() leaves _last_observation None on a fresh env."""
    env = ChopstickEnv(
        bridge=FakeBridge(
            reset_response=make_valid_reset_response(
                observation=[float("nan")] * OBSERVATION_SIZE
            )
        )
    )
    with pytest.raises(EnvironmentProtocolError):
        env.reset(seed=11)
    assert env._last_observation is None
