# Changelog

All notable changes to CHOPSTICK are recorded here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the project uses
[Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added

- Add grid-fin aerodynamic control and 8-channel action space ([ac3af68](https://github.com/darshi1337/chopstick-rl/commit/ac3af68e3b0648b7dcf9d584898ba75d53de3fcb))
- Add public chopstick API and Gymnasium registration ([a97ca00](https://github.com/darshi1337/chopstick-rl/commit/a97ca00dee613b37ca09708d65d3f1862f3ca2ef))
- Complete training, evaluation and bridge audit ([da6c7e1](https://github.com/darshi1337/chopstick-rl/commit/da6c7e1ffdc23d8d4d7cc89073f22c1d004e11fb))
- Add collision-free multi-worker orchestration (#37) ([51ef66a](https://github.com/darshi1337/chopstick-rl/commit/51ef66aff364cb4eab469dbc912f0ae429c53989))

### Fixed

- Check the repository stargazers in the star gate ([3a3e2c4](https://github.com/darshi1337/chopstick-rl/commit/3a3e2c44778780edeb0f5f6f7c55b150348214fd))
- Read stargazers with the sync token in the star gate ([0a00994](https://github.com/darshi1337/chopstick-rl/commit/0a00994e93e685912d411e929644a9f40606ec07))

### Security

- Support Python 3.11-3.12 and upgrade filelock and pillow (#6) ([fcd9632](https://github.com/darshi1337/chopstick-rl/commit/fcd9632ebf26bde9b3a73d118bf7788c8e3e3b9f))

## [0.1.0] - 2026-12-06

### Added

- Blender source models and generated FBX/texture assets for the Super
  Heavy-class booster, Mechazilla-style tower and launch site.
- Unity 6 project with rigid-body physics, engine, gimbal, RCS, fuel, wind,
  scripted catch arms, catch validation and two generated scenes.
- Gymnasium-style Python environment with a custom UDP bridge and a mock Unity
  server for tests without the editor.
- Independent PyTorch implementations of DQN, REINFORCE, GRPO, TRPO, PPO, PETS
  and AlphaZero-style MCTS.
- Common training, evaluation and plotting CLI with YAML configs, checkpoints,
  CSV summaries and TensorBoard output.
- PID baseline, comparison metrics, asset/build verification scripts and
  project documentation.

### Notes

- Mock training and live bridge smoke tests pass. No real Unity training
  results are claimed.
- The default PyTorch build is CPU-only. CUDA and Intel XPU are optional.
