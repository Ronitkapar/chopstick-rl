# Architecture

## Design principles

1. **One environment, any learner.** The Unity simulation owns physics and the
   catch rules. Every agent, including the seven bundled learners and any
   external Gymnasium agent, talks to the same observation/action contract; no
   algorithm gets a private environment.
2. **Physics is independent of RL.** C# never imports learning code, and Python
   never reimplements the dynamics. The only shared artifact is the numeric
   observation/action schema.
3. **Independent algorithm implementations.** Each algorithm under
   `python/chopstick_rl/algorithms/` owns its own loss, optimizer loop and
   buffer code using PyTorch primitives. No Stable-Baselines3, CleanRL or
   ML-Agents trainer imports.
4. **Configuration over hardcoding.** Hyperparameters and environment settings
   come from YAML.
5. **Two scenes, one logic.** `Training.unity` and `Visualization.unity` use the
   same C# physics and catching assemblies; only rendering/cameras differ.

## Top-level structure

| Path | Responsibility |
|---|---|
| `unity/Chopstick/Assets/Scripts/Physics/` | Rigidbody dynamics, engine, gimbal, RCS, fuel, wind |
| `unity/Chopstick/Assets/Scripts/Control/` | Control interface, manual keyboard controller |
| `unity/Chopstick/Assets/Scripts/Environment/` | Episode lifecycle, resets, disturbances, scene config |
| `unity/Chopstick/Assets/Scripts/Catching/` | Arm mechanism, hardpoint alignment, catch validation |
| `unity/Chopstick/Assets/Scripts/Communication/` | UDP bridge, message schema, episode reporting |
| `unity/Chopstick/Assets/Models/{Rocket,Mechazilla,Environment}/` | Imported Blender assets |
| `blender/{rocket,tower,environment}/` | Editable Blender source files |
| `python/chopstick/` | Stable public facade: `make`, registration, version |
| `python/chopstick_rl/environment/` | `ChopstickEnv` (Gymnasium API) and bridge client |
| `python/chopstick_rl/algorithms/` | Seven independent PyTorch learners |
| `python/chopstick_rl/networks/` | Shared MLP / distribution helpers |
| `python/chopstick_rl/training/` | `train.py` CLI, worker planning, checkpointing, seeding |
| `python/chopstick_rl/evaluation/` | Metrics, seeds, PID baseline, comparison tables |
| `python/chopstick_rl/visualization/` | TensorBoard writers and Matplotlib figures |
| `experiments/` | Configurations and immutable run outputs |

## Public API layer

`chopstick` is a thin facade over the implementation package:

```
import chopstick
        |
        +--> chopstick.make("SuperHeavyCatch-v0", ...) --> ChopstickEnv
        |
        +--> registration --> gymnasium.make(...) --> wrappers --> ChopstickEnv
                                      |
                                      v
                    UnityBridge (UDP) or MockUnityBridge (reference)
```

`chopstick.make` returns the raw `ChopstickEnv` so its custom methods are not
hidden by the Gymnasium wrapper stack. Callers that want Gymnasium's standard
wrappers can use `gymnasium.make` after importing `chopstick`.

Registration is centralised in
`python/chopstick_rl/environment/registration.py`. Importing either
`chopstick` or `chopstick_rl` registers `SuperHeavyCatch-v0` once, so the
facade is not required for advanced users, but external algorithm authors get a
small stable import surface. The environment never imports an algorithm.

## Data flow

```
Python trainer
  -> ChopstickEnv.step(action)                 [gymnasium-style]
  -> BridgeClient serializes action            [JSON over UDP]
  -> Unity ChopstickBridge receives command
  -> RocketController applies throttle/gimbal/RCS
  -> PhysX steps fixed DeltaTime (e.g. 1/100 s)
  -> CatchValidator evaluates hardpoints + velocity + orientation
  -> Unity serializes observation/reward/terminated/info
  -> BridgeClient returns (obs, reward, terminated, truncated, info)
```

Episodes are reset from Python (`reset()` -> deterministic seed + initial state)
or by Unity when `MaxStep` is reached. The bridge must support both paths and
tag every message with `episode_id` and `step_index` so late or duplicate
packets can be discarded.

## Unity / Python bridge

The bridge is intentionally **not** built on `mlagents-envs`:

- `mlagents-envs` pins `numpy<1.24`, which is incompatible with the
  PyTorch 2.x / `numpy==2.x` stack used for independent algorithm code.
- Our observation and action spaces are fixed and numeric; we do not need the
  ML-Agents trainer, curriculum, or side-channel machinery.
- A small owned protocol keeps the seven algorithms on exactly the same
  contract and avoids silently inheriting someone else's PPO implementation.

Protocol (implemented in Phase 5):

- Transport: UDP on `127.0.0.1:55001` (configurable port per worker).
- Request: `{episode_id, step_index, action, reset, seed}`.
- Response: `{episode_id, step_index, observation, reward, terminated, truncated, info}`.
- Observations are float arrays normalized by documented constants; `info` carries
  catch diagnostics and component rewards.
- Timeouts fail loudly, never silently producing a zero reward. Responses with a
  stale `observation_version`, mismatched `episode_id`/`step_index`, or a
  non-finite observation are rejected with an actionable error. Unity drops stale
  action packets and resets its internal episode ID from the request.

If the team later chooses to use the ML-Agents C# package, it can be added to
`Packages/manifest.json`, but the Python learning stack stays independent.

## Determinism and reproducibility

- Each run records: resolved config and SHA-256 config hash, git commit/branch and
  dirty flag when available, seed, Unity/mock mode, requested and resolved device,
  Python/package versions, start/finish times and wall-clock duration.
- Reset seeds flow from Python into Unity's disturbance RNG; physics uses a
  fixed timestep so the same seed reproduces the same initial conditions.
- Multiple parallel Unity workers use distinct ports; results are aggregated by
  seed, never by picking the best run.

## Sample accounting

The trainer records three counters separately:

| Counter | Meaning |
|---|---|
| `real_env_steps` | Actual Unity `step()` calls |
| `model_sim_steps` | PETS imagined rollouts inside the learned dynamics model |
| `search_sim_steps` | AlphaZero MCTS simulations (GRPO group rollouts remain real steps) |

Sample-efficiency plots always label which counter they use. See
[EXPERIMENTS.md](EXPERIMENTS.md).

## Currently implemented vs reserved

Implemented in Phase 1: directory structure, dependency lock, config skeleton,
verification script, documentation, package metadata, and the public
`chopstick` facade with Gymnasium registration and the first API contract tests.

Implemented in Phase 2: procedural Blender sources and generated FBX/PNG assets
(see [ASSETS.md](ASSETS.md)), plus Unity Editor scripts that create materials and
assemble both scenes.

Implemented in Phase 3: configurable C# rigid-body dynamics, engine/gimbal/RCS,
fuel and wind, a manual keyboard controller, and a Python reference model used
for executable equation tests.

Implemented in Phase 4: scripted catch arms, hardpoint/tip alignment checks,
catch validation with dwell and safety limits, collision-based unsafe-contact
reporting, and a Python reference validator with tests.

Implemented in Phase 5: the 36-float observation builder, shared reward
calculator, UDP/JSON bridge on the Unity side, and the Python `ChopstickEnv`,
`UnityBridge` client and local mock server. Integration tests exercise real UDP
round trips against the mock server.

Implemented in Phase 6: DQN, REINFORCE, GRPO, TRPO, PPO, PETS and
AlphaZero-inspired MCTS as separate PyTorch modules behind a common agent
interface. Each has a smoke test using the mock environment.

Implemented in Phase 7: `training/train.py` with resolved config/metrics/version
artifacts and true non-updating evaluation, seven YAML configs, episode CSV/
TensorBoard logging, checkpoints, PID baseline, a comparison CLI, metrics and
four Matplotlib figures.

The C# project compiled cleanly in Unity 6000.3.29f1 and a live play-mode UDP
round-trip passed on the preceding 33-float build. The grid-fin update (36-float
observations, 8 actions) still needs its Unity compile, re-import and live
round-trip verified on the Fedora machine. **No real Unity training results are
reported yet**; algorithm smoke tests still use the mock environment.

All Phase 1-7 module boundaries now contain implementations: Python algorithms,
environment, networks, training, evaluation, visualization, Unity scripts and
the Blender asset pipeline.
