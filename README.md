# CHOPSTICK

<p align="center">
  <img src="docs/assets/logo.png" alt="Two crossed chopsticks" width="240">
</p>

**Teaching rockets how to come home.**

[![CI](https://github.com/darshi1337/chopstick-rl/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/darshi1337/chopstick-rl/actions/workflows/ci.yml)
[![CodeQL](https://github.com/darshi1337/chopstick-rl/actions/workflows/codeql.yml/badge.svg?branch=main)](https://github.com/darshi1337/chopstick-rl/actions/workflows/codeql.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![PRs welcome](https://img.shields.io/badge/PRs-welcome-brightgreen.svg)](CONTRIBUTING.md)
[![Python 3.11 | 3.12](https://img.shields.io/badge/python-3.11%20%7C%203.12-blue.svg)](python/pyproject.toml)

[Contributing](CONTRIBUTING.md) | [Development](docs/DEVELOPMENT.md) | [Code of Conduct](CODE_OF_CONDUCT.md) | [Security](SECURITY.md) | [Support](SUPPORT.md) | [License](LICENSE)

A Gymnasium environment for landing a SpaceX Super Heavy-class booster on a
Mechazilla-style catch tower. The physics run in Unity 6; the agent can be
anything that speaks the Gymnasium API.

## Why CHOPSTICK

- **Bring your own agent.** Stable-Baselines3, CleanRL, a custom PyTorch policy
  or your own loop all work through the standard spaces and five-value `step`.
- **One shared environment.** Physics, rewards and catch rules live in Unity, so
  every learner faces the same task.
- **Seven reference learners.** DQN, PPO, TRPO, GRPO, REINFORCE, PETS and
  AlphaZero-inspired MCTS, each implemented independently in PyTorch.
- **No Unity required to start.** A reference dynamics model lets you test an
  agent before connecting the editor.
- **Reproducible experiments.** A common trainer, multi-seed runs, a PID
  baseline, metrics and comparison plots.

## Environment at a glance

| Item | Value |
|---|---|
| Interface | Gymnasium 1.x: `reset`, `step`, `render`, `close` |
| Observation | 36 floats |
| Action | 8 continuous channels, or 6561 discrete grid actions |
| Simulation | Unity 6 / PhysX with a C# UDP bridge |
| Python | 3.11 or 3.12, with PyTorch reference agents included |

## Project layout

- `unity/Chopstick` — Unity 6 simulation, C# physics and bridge.
- `blender` — source models for the booster, tower and launch site.
- `python/chopstick` — public API facade.
- `python/chopstick_rl` — environment, bridge, networks, trainer and evaluation.
- `python/chopstick_rl/algorithms` — the seven reference learners.
- `python/configs` — YAML hyperparameters.
- `python/examples` — a random episode and a custom agent.
- `docs` — API, environment, physics, algorithm and experiment guides.
- `scripts` — setup, asset, bridge and syntax checks.

## Documentation

- **Use the environment:** [API guide](docs/API.md),
  [environment contract](docs/ENVIRONMENT.md).
- **Understand the design:** [architecture](docs/ARCHITECTURE.md),
  [physics](docs/PHYSICS.md), [RL algorithms](docs/RL_ALGORITHMS.md).
- **Run experiments:** [experiments guide](docs/EXPERIMENTS.md),
  [benchmark protocol](docs/BENCHMARK_PROTOCOL.md),
  [results and claims policy](docs/RESULTS.md),
  [results index](docs/results/index.yaml).
- **Build and maintain:** [development guide](docs/DEVELOPMENT.md),
  [3D assets](docs/ASSETS.md), [troubleshooting](docs/TROUBLESHOOTING.md).
- **History:** [changelog](CHANGELOG.md).

## Project status

| Phase | Status |
|---|---|
| Foundation and tooling | Complete |
| Blender assets | Implemented; Unity re-import pending |
| Physics and manual control | Implemented; pre-grid-fin Unity run verified |
| Catching arms and validation | Implemented; scene wiring verified |
| Python environment and bridge | Implemented; live 36-float round-trip pending |
| Seven RL algorithms | Implemented; mock-validated |
| Experiments and comparison | Implemented; no Unity results claimed |

Short version:

- Python checks, mock training, all seven algorithm CLIs and the comparison
  pipeline pass.
- The pre-grid-fin Unity build compiled, built both scenes and completed a live
  UDP reset plus five steps.
- The grid-fin build still needs its Unity compile, asset re-import and live
  36-float/8-action round-trip.
- The full physics acceptance matrix (hover, fuel burn, manual catch) is still
  pending.
- Mock runs are smoke tests, not benchmarks. No Unity training result is claimed
  (see the [results and claims policy](docs/RESULTS.md) and
  [results index](docs/results/index.yaml)).

## Contributing

Contributions are welcome. Read [CONTRIBUTING.md](CONTRIBUTING.md) first, then
pick a
[`good first issue`](https://github.com/darshi1337/chopstick-rl/issues?q=is%3Aissue+is%3Aopen+label%3A%22good+first+issue%22)
or ask in
[Q&A](https://github.com/darshi1337/chopstick-rl/discussions/categories/q-a).
Report security issues through [SECURITY.md](SECURITY.md), not in a public
issue.

## Ground rules

Physics and RL stay independent. Hyperparameters live in YAML. Every claim is
tested or clearly marked as pending. This is an approximation inspired by a
Super Heavy-class booster, not a reproduction of SpaceX's flight model.

## License

MIT. See [LICENSE](LICENSE).

## Contributors

Thanks to everyone who has contributed.

<!-- contributors:start -->
<p>
  <a href="https://github.com/darshi1337"><img src="https://github.com/darshi1337.png?size=100" width="50" alt="darshi1337" /></a> <a href="https://github.com/Ronitkapar"><img src="https://github.com/Ronitkapar.png?size=100" width="50" alt="Ronitkapar" /></a>
</p>
<!-- contributors:end -->
