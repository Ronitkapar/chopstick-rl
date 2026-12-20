# Environment contract

The environment contract was specified in Phase 1 and is implemented in Phase 5.
Every algorithm uses this exact contract; differences in action granularity are
documented in [RL_ALGORITHMS.md](RL_ALGORITHMS.md#2-action-space-differences).
The public entry point and custom-agent guide are in [API.md](API.md).

## Gymnasium-style API

```python
import chopstick

env = chopstick.make("SuperHeavyCatch-v0", use_unity=False)
try:
    observation, info = env.reset(seed=42)
    observation, reward, terminated, truncated, info = env.step(
        env.action_space.sample()
    )
finally:
    env.close()
```

`gymnasium.make("SuperHeavyCatch-v0", use_unity=False)` also works after
importing `chopstick`. Illustrative interface summary (not runnable as-is):

<!-- docs-test: illustrative -->
```python
class ChopstickEnv(gym.Env):
    observation_space: spaces.Box      # normalized float32 vector
    action_space: spaces.Box | spaces.Discrete
    def reset(self, *, seed=None, options=None) -> tuple[Obs, dict]
    def step(self, action) -> tuple[Obs, float, bool, bool, dict]
    def get_observation(self) -> Obs
    def render(self) -> None
    def close(self) -> None
```

`reset(seed=...)` must produce reproducible initial conditions in both Python
and Unity. `info` contains diagnostics and the reward breakdown; it is required,
not optional, because the comparison plots read from it. `get_observation()`
returns a copy of the latest observation without stepping, and `render()` is a
compatibility hook because human rendering belongs to the Unity window. Only an
empty `options` mapping is currently accepted; unknown per-episode overrides fail
loudly.

## Observation space

All values are normalized to roughly $[-1,1]$; scale constants live in a YAML
config and are shared by every algorithm. The vector order is fixed.

| # | Observation | Description | Normalization |
|---|---|---|---|
| 0-2 | Rocket position | Position relative to tower, $(x,y,z)$ | divide by configured position scale |
| 3-5 | Linear velocity | $(v_x,v_y,v_z)$ | divide by velocity scale |
| 6-9 | Orientation | Quaternion $(x,y,z,w)$, normalized | unit norm |
| 10-12 | Angular velocity | $(\omega_x,\omega_y,\omega_z)$ | divide by angular scale |
| 13 | Fuel remaining | $m_p / m_{p,0}$ | $[0,1]$ |
| 14-16 | Target position | Catching region $(x,y,z)$ | divide by position scale |
| 17-19 | Relative position | $p_{\text{rocket}} - p_{\text{target}}$ | divide by position scale |
| 20-22 | Relative velocity | $v_{\text{rocket}} - v_{\text{target}}$ | divide by velocity scale |
| 23-26 | Target orientation | Desired quaternion | unit norm |
| 27-29 | Arm state | Arm angles / open-closed state | divide by configured limits |
| 30-32 | Wind | Wind vector | divide by max wind speed |
| 33 | Grid-fin pitch pair | Normalized deflection of the $\pm X$ pair | $[-1,1]$ |
| 34 | Grid-fin yaw pair | Normalized deflection of the $\pm Z$ pair | $[-1,1]$ |
| 35 | Dynamic pressure | $q=\tfrac12\rho\lVert v_{\text{rel}}\rVert^2$ | divide by `dynamicPressureScale` |

Any change to this ordering is a breaking change and requires a version bump in
`info["observation_version"]`. Current version: **2** (36 floats; version 1 was
the original 33-float vector without grid-fin state).

### Response validation and sanity bounds

`ChopstickEnv.observation_space` is `Box(low=-100.0, high=100.0, shape=(36,), dtype=float32)`.
Nominal trajectories stay near $[-1, 5]$, while legitimate exploratory maneuvers
(such as sustained full-throttle climbs or high-speed horizontal flight) can
exceed $10.0$ in normalized position or dynamic pressure. The $[-100.0, 100.0]$
sanity range accommodates those physical trajectories while still catching
unnormalized units (e.g. raw metres, fuel mass, or unscaled dynamic pressure)
and numerical blowups.

**Reject rather than clip.** `ChopstickEnv` validates every bridge response on
both `reset()` and `step()` and raises `EnvironmentProtocolError` (carrying
`.field`, `.expected`, and `.value`) on any contract violation rather than
silently clipping out-of-range observations. Silent clipping would hide broken
normalization scales, diverging physics, or corrupted packets and quietly poison
learner updates. Specifically:

- `observation` must be a 1-D numeric (non-boolean) sequence or `ndarray` of
  shape `(36,)`, all values finite and within `[-100.0, 100.0]`.
- On `step()`, `reward` must be a finite real number (not `bool`), and
  `terminated` and `truncated` must be strict booleans.
- On both `reset()` and `step()`, `info` must be a mapping containing all 16
  documented keys (`observation_version == 2`, boolean `catch_success`, string
  `termination_reason`, and finite real values for `position_error`,
  `relative_velocity`, `orientation_error`, `fuel_used`, the eight reward
  components, and `episode_reward`). Extra keys are preserved.
- Failed validation never overwrites `get_observation()`.

## Action space

Continuous (`spaces.Box`, shape `(8,)`):

| Index | Control | Range |
|---|---|---|
| 0 | Main engine throttle | $[0,1]$ |
| 1 | Gimbal X | $[-1,1]$ |
| 2 | Gimbal Z | $[-1,1]$ |
| 3 | RCS pitch (about body X) | $[-1,1]$ |
| 4 | RCS yaw (about body Z) | $[-1,1]$ |
| 5 | RCS roll (about body Y) | $[-1,1]$ |
| 6 | Grid-fin pitch pair (fins on $\pm X$) | $[-1,1]$ |
| 7 | Grid-fin yaw pair (fins on $\pm Z$) | $[-1,1]$ |

Discrete algorithms use the 6561-action quantized grid defined in
[RL_ALGORITHMS.md](RL_ALGORITHMS.md#2-action-space-differences). Unity receives
the eight physical control values in both cases. Continuous actions with a
non-finite value or a channel outside its documented range are rejected before
a packet is sent; discrete actions must be integer indices in `[0, 6561)`.

Keyboard manual control maps directly onto the same eight controls so that a human
can test episodes and perform a catch without any RL agent. Mapping:
W/S throttle, A/D gimbal X, Q/E gimbal Z, I/K RCS pitch, J/L RCS yaw,
U/O RCS roll, Z/C grid-fin pitch, V/B grid-fin yaw.
`ChopstickSimulation` attaches this controller by default; the bridge replaces
it through `SetControlSource(IControlSource)`.

## Reward function (implemented in Unity and mirrored by the mock)

Let $d_t=\lVert \mathbf p_t-\mathbf p_{\text{target}}\rVert$,
$\mathbf p_t^{xy}$ the horizontal position, $\theta_t$ the angle between the
booster's up-axis and the target up-axis, and $\Delta f_t$ the fuel consumed
this step. The per-step reward is:

$$
\begin{aligned}
r_t = {} & w_p \frac{d_{t-1}-d_t}{s_p} \\
        &- w_h \frac{\lVert \mathbf p_t^{xy}-\mathbf p_{\text{target}}^{xy}\rVert}{s_p}
        - w_o \bigl(1-\cos\theta_t\bigr)
        - w_v \frac{\lVert \mathbf v_t-\mathbf v_{\text{target}}\rVert}{s_v} \\
        &- w_\omega \frac{\lVert \boldsymbol\omega_t\rVert}{s_\omega}
        - w_f \Delta f_t
        - w_{\text{time}}
\end{aligned}
$$

Terminal contributions:

| Event | Reward |
|---|---|
| Valid catch (all conditions met) | $+R_{\text{catch}}$ (large) |
| Crash / excessive impact speed | $-P_{\text{crash}}$ |
| Unsafe tower contact (not a valid catch) | $-P_{\text{unsafe}}$ |
| Out of bounds / missed tower | $-P_{\text{miss}}$ |
| Episode timeout without catch | $-P_{\text{timeout}}$ |

**Avoiding degenerate policies.**

- The catch reward is only granted by `CatchValidator`, never by proximity.
- A constant negative time penalty removes the incentive to hover indefinitely.
- The progress term is potential-based ($d_{t-1}-d_t$), so hovering yields zero
  progress and still pays the time penalty.
- If a proximity bonus is added, it must be gated on continued descent and
  documented here before enabling.

All weights are configurable in `EpisodeConfig` and are recorded in every run.
The initial weights are starting points for tuning, not claims of optimality.
`RewardCalculator` returns the step reward plus any terminal reward; the
individual components are reported in `info` so a test can verify that they sum
to the scalar reward. The mock bridge mirrors the same component names and
cumulative `info["episode_reward"]` semantics.

## Termination and truncation

`terminated=True` on: valid catch, crash, unsafe contact, out-of-bounds,
or loss of control beyond a configurable threshold.
`truncated=True` when `max_episode_steps` is reached.

`info` includes `catch_success`, `position_error`, `relative_velocity`,
`orientation_error`, `fuel_used`, `termination_reason`, `episode_reward` and the
reward breakdown (`reward_progress`, `reward_alignment`, `reward_orientation`,
`reward_velocity`, `reward_angular`, `reward_fuel`, `reward_time`,
`reward_terminal`).
`position_error`, `relative_velocity` and `orientation_error` are reported from
the **live state on every step**; catch-only validator results replace them on
success. This keeps comparison metrics meaningful for failed episodes too.

Phase 4 implements the validator in `Scripts/Catching/CatchValidator.cs`. It
checks arm-tip/hardpoint distance, vertical and horizontal alignment, tilt,
relative and angular velocity, arm engagement, a dwell time and the absence of
unsafe tower contact. All conditions must hold; a tower touch alone sets
`unsafe_contact` and a failure reason, never `catch_success=True`. Arm state and
engagement flags are exposed through `GetArmState()` for the observation vector.

## Episode statistics

Every episode is recorded with: seed, steps, return, success flag, component
rewards, fuel used, final position/velocity/orientation errors, and step counter
type. These feed directly into the comparison framework.

## Scenes

| Scene | Purpose | Properties |
|---|---|---|
| `Training.unity` | Fast, headless-friendly data collection | minimal rendering, fixed physics timestep, optional parallel workers, automated resets |
| `Visualization.unity` | Demonstration | full models, plumes, animated arms, multiple cameras, live telemetry overlay |

Both scenes reference the **same** C# physics and catching components; only
presentation differs. Training does not depend on the visualization scene.

## Integration tests (Phase 5)

Implemented: `python/tests/integration/test_unity_bridge.py` starts a local UDP
mock server speaking the same JSON protocol as `ChopstickBridge.cs` and verifies
reset, step, timeout handling, stale episode/step rejection, finite observations,
the Gymnasium wrapper, reward-component sums, arm-state signs and discrete
action mapping. `scripts/check_bridge.py` performs a reset plus five steps
against a live Unity editor. A Unity-Editor-in-the-loop run is still required
before reporting real results.

1. Reset returns the documented observation shape and finite values.
2. A zero action produces the documented gravity response.
3. Full throttle produces upward acceleration consistent with PHYSICS.md.
4. `step()` round-trips all eight controls and reports them in `info`.
5. Reward components sum to the returned scalar reward.
6. Success is only possible through the catch validator; touching the tower
   elsewhere never yields `catch_success=True`.
7. A seeded reset reproduces the same initial observation and wind.
