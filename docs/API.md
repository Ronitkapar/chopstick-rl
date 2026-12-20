# CHOPSTICK API

This document is the public API contract for the environment. It is aimed at
algorithm authors who should not need to know how the Unity simulation is
built. The environment does not import the bundled learners; any
Gymnasium-compatible agent can use it. The numerical observation/action layout
lives in [ENVIRONMENT.md](ENVIRONMENT.md); physics assumptions live in
[PHYSICS.md](PHYSICS.md).

> **Status.** The public facade, Gymnasium registration, reset/step contract,
> `get_observation()` and the rendering hook are implemented and tested against
> the in-process mock bridge. A live Unity round-trip with the current grid-fin
> build is still pending on the Fedora machine.

## Install and import

```bash
uv sync --project python
python/.venv/bin/python -c "import chopstick; print(chopstick.__version__)"
```

```python
import chopstick
```

`chopstick` is the stable public package. The implementation remains in
`chopstick_rl`, which the reference algorithms, training CLI and tests import
directly. Standalone `python` blocks in this document run in CI against
`use_unity=False`; interface sketches are explicitly marked as illustrative.

## Create an environment

```python
import chopstick

env = chopstick.make("SuperHeavyCatch-v0", use_unity=False)
try:
    observation, info = env.reset(seed=42)
    while True:
        observation, reward, terminated, truncated, info = env.step(
            env.action_space.sample()
        )
        if terminated or truncated:
            break
finally:
    env.close()
```

`use_unity=False` uses the in-process reference dynamics and catch validator.
It is intended for API tests and smoke runs. Reported training results must use
the Unity bridge (`use_unity=True`, the default).

Importing `chopstick` also registers the environment with Gymnasium:

```python
import gymnasium as gym
import chopstick  # registration side effect

env = gym.make("SuperHeavyCatch-v0", use_unity=False)
try:
    observation, info = env.reset(seed=42)
    # gym.make returns the standard wrapper stack; use env.unwrapped for
    # get_observation() and other ChopstickEnv-specific methods.
    latest = env.unwrapped.get_observation()
finally:
    env.close()
```

### `make()` arguments

| Argument | Meaning |
|---|---|
| `env_id` | Registered id; currently `"SuperHeavyCatch-v0"`. |
| `config` | YAML-shaped dictionary, e.g. `{"environment": {"control_mode": "discrete"}}`. |
| `use_unity` | `True` (default) uses the UDP bridge; `False` uses the mock. |
| `bridge` | Optional pre-built bridge object for tests or custom transports. |
| `render_mode` | `None` (default) or `"human"`; see [Rendering](#rendering). |

## Environment interface

`chopstick.make()` returns a `chopstick.ChopstickEnv` directly, so its custom
methods are not hidden behind Gymnasium wrappers. Unity already truncates
episodes at its configured step limit. Illustrative interface summary (not
runnable as-is):

<!-- docs-test: illustrative -->
```python
class ChopstickEnv:
    action_space: gymnasium.spaces.Space
    observation_space: gymnasium.spaces.Box

    def reset(self, *, seed=None, options=None): ...
    def step(self, action): ...
    def get_observation(self): ...
    def render(self): ...
    def close(self): ...
```

### `reset(seed=None, options=None)`

Returns `(observation, info)`. The optional `seed` is forwarded to Unity's
disturbance RNG and makes initial conditions reproducible.

`options` is part of the Gymnasium signature. No per-episode overrides are
implemented yet, so only an empty mapping is accepted. Unknown keys raise
`ValueError` instead of being silently ignored. Difficulty levels, initial
altitudes and wind overrides are later-phase work.

### `step(action)`

Returns the Gymnasium five-tuple (illustrative unpacking):

<!-- docs-test: illustrative -->
```python
observation, reward, terminated, truncated, info
```

- Continuous mode accepts a `Box(8,)` float action. Non-finite values and
  out-of-range channels raise `ValueError` before a packet is sent.
- Discrete mode accepts an integer in `[0, 6561)` and decodes it to the same
  eight physical controls; a non-integer index raises `TypeError`.
- Invalid shapes raise `ValueError` before a packet is sent.
- `terminated` means the catch/crash/unsafe-contact rules fired.
- `truncated` means the episode reached its configured step limit.
- `info` contains the reward breakdown, catch diagnostics and
  `observation_version`.

### Response validation

`ChopstickEnv` validates every bridge response before returning it or updating
`get_observation()`, raising `chopstick.EnvironmentProtocolError` (also exported
from `chopstick_rl.environment`, subclass of `RuntimeError` with `.field`,
`.expected`, and `.value` attributes) on malformed responses:

- `reset()` validates that the response is a mapping, `observation` is a 1-D
  numeric (non-boolean) vector of shape `(36,)` with all finite values inside
  `[-100.0, 100.0]`, and `info` is a mapping containing all 16 required keys
  with valid types and finite numeric values.
- `step()` enforces all `reset()` checks plus finite real `reward` (not `bool`)
  and strict boolean `terminated` and `truncated`.
- Out-of-range observations are **rejected**, never silently clipped, so scale
  mismatches or numerical blowups fail loudly instead of corrupting training.

### `get_observation()`

Returns a copy of the most recent observation without stepping or sending a
packet. It raises `RuntimeError` before the first `reset()`. This is useful for
logging and for planners that need the current state between decisions.

### `close()`

Closes the UDP socket when the environment owns one. It is safe to call from a
`finally` block. The mock bridge needs no resources.

## Spaces

### Observation

The current observation is a `Box(low=-100.0, high=100.0, shape=(36,), dtype=float32)`
vector. It is numerical, not
pixel-based: position, velocity, orientation, angular velocity, fuel, target,
relative state, arm state, wind, grid-fin state and dynamic pressure. See
[ENVIRONMENT.md](ENVIRONMENT.md#observation-space) for the exact order,
normalisation and sanity-range rationale. Out-of-range or non-finite values
raise `EnvironmentProtocolError` rather than being clipped.

The observation builder is fixed for API version 2. A future phase will add
configurable observation functions and camera observations; this document will
be updated when those exist.

### Action

Continuous mode (illustrative space definition):

<!-- docs-test: illustrative -->
```python
Box(low=[0, -1, -1, -1, -1, -1, -1, -1],
    high=[1, 1, 1, 1, 1, 1, 1, 1],
    shape=(8,), dtype=float32)
```

The eight channels are throttle, gimbal X/Z, RCS pitch/yaw/roll, grid-fin pitch
pair and grid-fin yaw pair. Discrete mode uses `Discrete(6561)` (`3^8`): throttle
is quantised to 0/0.5/1 and every other channel to -1/0/+1. The discrete grid is
a convenience for DQN/AlphaZero-style experiments, not a claim that three levels
are sufficient for high-performance control.

```python
import chopstick

env = chopstick.make(
    "SuperHeavyCatch-v0",
    use_unity=False,
    config={"environment": {"control_mode": "discrete"}},
)
try:
    observation, info = env.reset(seed=0)
    observation, reward, terminated, truncated, info = env.step(0)
finally:
    env.close()
```

## `info` diagnostics

Every response includes an `info` mapping. The current keys are:

| Key | Meaning |
|---|---|
| `observation_version` | Schema version; must be `2` for the 36-float contract. |
| `catch_success` | `CatchValidator` accepted the catch. |
| `position_error`, `relative_velocity`, `orientation_error` | Catch/terminal diagnostics. |
| `fuel_used` | Propellant consumed in the episode. |
| `termination_reason` | `catch_validated`, `unsafe_tower_contact`, `crash`, `timeout`, or empty. |
| `reward_progress`, `reward_alignment`, `reward_orientation`, `reward_velocity`, `reward_angular`, `reward_fuel`, `reward_time`, `reward_terminal` | Independent reward components; they sum to the step reward. |
| `episode_reward` | Cumulative reward for the current episode. |

Algorithms must not parse Unity internals. Everything public travels through
this mapping and the observation vector.

## Rendering

The Unity application window is the renderer. Python does not receive RGB
frames in this version, so `render_mode` supports only `None` and `"human"`.

```python
import chopstick

env = chopstick.make("SuperHeavyCatch-v0", use_unity=False, render_mode="human")
try:
    env.render()  # compatibility hook; returns None
finally:
    env.close()
```

Omit `use_unity=False` when connecting to a live Unity window.

Requesting `"rgb_array"` raises `ValueError`. Do not interpret `render()` as a
promise that frames are available to Python. For visual inspection, run Unity
with `Visualization.unity` and drive it through the bridge. A Python-side
visualisation launcher is a later phase.

## Reproducibility

- `reset(seed=...)` seeds the Unity disturbance RNG; the bridge also tags each
  episode.
- The physics timestep is fixed at 0.01 s in the Unity configuration.
- Every training run records the seed, configuration and environment version.
- The mock bridge is deterministic for a fixed seed and is for tests/smoke runs,
  not reported benchmark results.

## Custom algorithms

A custom agent only needs the standard spaces and the five-value `step()`:

```python
import chopstick

env = chopstick.make("SuperHeavyCatch-v0", use_unity=False)
observation, info = env.reset(seed=0)

for step in range(100):
    action = env.action_space.sample()
    observation, reward, terminated, truncated, info = env.step(action)
    if terminated or truncated:
        break

env.close()
```

A minimal trainable interface is shown in
[`python/examples/custom_agent.py`](../python/examples/custom_agent.py). The
reference agents use a richer internal interface because their update rules
differ; the environment never imports an agent.

## Mock vs Unity

| Mode | Physics | Use |
|---|---|---|
| `use_unity=False` | Python reference dynamics | Fast API tests, smoke runs, CI |
| `use_unity=True` | Unity PhysX + C# components | Authoritative training/evaluation |

The mock mirrors the observation/action/reward contract, not every Unity
collision detail. Never present mock numbers as benchmark results.

## Known limitations

- No RGB frames or Python camera feed.
- No per-episode difficulty/initial-condition options yet.
- Observation layout is fixed; configurable observation functions are later work.
- No `chopstick/wrappers/`, `chopstick/rewards/` or `chopstick/spaces/` modules
  yet; those are planned with the developer-experience phase.
- The 36-float/8-action contract is exercised against the mock bridge and the
  Python tests, but the Unity grid-fin build still needs its live compile,
  re-import and round-trip check.
- No real Unity training results are claimed; mock runs are smoke tests only.

## Related documents

- [Environment contract](ENVIRONMENT.md)
- [Architecture](ARCHITECTURE.md)
- [Physics assumptions](PHYSICS.md)
- [Experiments](EXPERIMENTS.md)
- [Development guide](DEVELOPMENT.md)
