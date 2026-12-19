# Experiments and comparison methodology

The Phase 6-7 machinery is implemented: one training CLI, seven YAML configs,
resolved config and run metadata, checkpoints, episode CSVs, TensorBoard logs, a
PID baseline, comparison summaries and four Matplotlib figures. The full path is
exercised against the local mock in the test suite. **No real Unity results exist
yet and none are claimed here.** Run multi-seed experiments against Unity before
using these plots for comparisons; see the
[results and claims policy](RESULTS.md),
[benchmark protocol](BENCHMARK_PROTOCOL.md), and
[results index](results/index.yaml).

## Common training interface

One entry point handles all seven algorithms:

```bash
python -m chopstick_rl.training.train \
  --algorithm ppo \
  --config configs/ppo.yaml \
  --seed 1 \
  --output-dir ../../experiments/results/ppo_seed1
```

Supported flags:

| Flag | Meaning |
|---|---|
| `--algorithm` | `dqn`, `reinforce`, `grpo`, `trpo`, `ppo`, `pets` or `alphazero` |
| `--config` | Algorithm YAML, layered over `configs/base.yaml` |
| `--seed` | Base seed; episode `i` uses `seed + i` |
| `--episodes` | Override `experiment.episodes` |
| `--max-steps` | Override the per-episode algorithm step limit (and mock truncation) |
| `--checkpoint-every` | Override `experiment.checkpoint_every_episodes` |
| `--output-dir` | Run artifact directory |
| `--log-dir` | TensorBoard directory (default `<output-dir>/tensorboard`) |
| `--device` | `cpu`, `cuda` or `xpu`; availability is checked before training |
| `--resume` | Load `<output-dir>/checkpoints/latest.pt` |
| `--eval` | Load the checkpoint and run a **non-updating** evaluation |
| `--eval-deterministic` / `--no-eval-deterministic` | Deterministic evaluation actions (default true) |
| `--use-mock` | Local reference bridge; smoke tests only |

DQN and AlphaZero require `environment.control_mode: discrete`. Their shipped
configs set it. The trainer also checks the algorithm's declared action-space
type against the resolved environment and fails loudly on a mismatch.

Hyperparameters live in YAML, never hardcoded in the algorithm modules.

## Multi-worker runs

Parallel workers use consecutive UDP ports and distinct seeds. Generate and
validate the plan before starting Unity instances:

```bash
python -m chopstick_rl.training.workers \
  --workers 4 --base-port 55001 --base-seed 42 --output-root ../experiments/results
```

The plan assigns ports `55001`-`55004`, seeds `42`-`45` and one output directory
per worker. Duplicate host/port pairs, duplicate seeds and duplicate output
directories are rejected. Start one Unity instance per port; the Python side can
then use `WorkerPool` from `chopstick_rl.training.workers` or construct
`ChopstickEnv` with an explicit `BridgeConfig` for each worker.

Every run remains keyed by worker and seed. Aggregate across all assigned
workers; never select the best worker or seed after the fact.

## Configuration layering

`configs/base.yaml` holds shared environment, physics, logging and seeding
settings. Each algorithm config overrides only what it needs. The run directory
contains the fully resolved values together with provenance:

```
experiments/results/<algorithm>_seed<N>/
├── config.yaml              # fully resolved configuration
├── run_metadata.json        # versions, seed, device, git revision, config hash, timing
├── checkpoints/latest.pt
├── tensorboard/
├── episodes.csv
└── summary.json
```

`run_metadata.json` records the resolved-config SHA-256, start/finish times,
wall-clock duration, Python/platform versions, package versions, requested and
resolved device, Unity/mock mode, git commit/branch/dirty flag (when available),
and separate real/model/search step totals. `summary.json` is the compact
machine-readable result for scripts and comparison tables.

## Metrics

| Metric | Source | Purpose |
|---|---|---|
| Catch success rate | `info["catch_success"]` | Primary task performance |
| Average episode return | env reward | Overall learning |
| Sample efficiency | step counters | Learning speed |
| Training time | wall clock | Computational cost |
| Fuel consumption | `info["fuel_used"]` | Control efficiency |
| Position error | `info["position_error"]` | Alignment accuracy |
| Catch relative velocity | `info["relative_velocity"]` | Safety |
| Generalization score | held-out seeds/wind | Robustness |

`episodes.csv` has at least `episode`, `algorithm`, `seed`, `base_seed`,
`episode_reward`, `steps`, `catch_success`, `fuel_used`, `position_error`,
`relative_velocity`, `model_steps` and `search_steps`.

## Sample accounting (mandatory)

Three counters are logged separately and never merged:

| Counter | Increment when |
|---|---|
| `real_env_steps` | A command is sent to Unity and a response is received |
| `model_sim_steps` | PETS imagined a transition inside its learned model |
| `search_sim_steps` | AlphaZero MCTS simulated a transition; GRPO group rollouts remain real steps |

Sample-efficiency figures must state which counter they use. A PETS result with
10k real steps and 10M model steps is *not* directly comparable to PPO at 10k
real steps; both curves are plotted with real steps on the x-axis and compute
cost shown separately.

## Comparison CLI

After two or more runs exist, build the cross-algorithm artifacts:

```bash
python -m chopstick_rl.evaluation.compare \
  --runs ../experiments/results/ppo_seed1 \
         ../experiments/results/ppo_seed2 \
         ../experiments/results/dqn_seed1 \
  --output-dir ../experiments/results/comparison
```

The comparison directory contains:

- `comparison_episodes.csv` — all loaded episode rows;
- `comparison_summary.csv` and `comparison_summary.json` — seed/run-level
  per-algorithm means, standard deviations, min–max ranges, 95% Student-t
  confidence-interval half-widths, seed counts, and step totals;
- `reward_vs_steps.png` — across-seed mean episode reward against real steps
  (with shaded `± 1 std` band when `seeds >= 2`);
- `success_vs_steps.png` — across-seed rolling catch-success rate against real
  steps (with shaded `± 1 std` band when `seeds >= 2`);
- `catch_accuracy.png` — position-error and relative-velocity distributions;
- `algorithm_summary.png` — mean reward and success rate.

The non-RL PID baseline is optional and is evaluated on the same environment:

```bash
python -m chopstick_rl.evaluation.compare \
  --runs ../experiments/results/ppo_seed1 \
  --output-dir ../experiments/results/comparison_with_pid \
  --include-pid --pid-episodes 5 --pid-seed 1000
```

Add `--pid-use-mock` only for a local smoke test. The PID controller is a
reference for control performance and sample cost, not an RL algorithm. Every
figure must include all available seeds and the baseline; no figure may show
only the best run.

## Statistical protocol

See [docs/BENCHMARK_PROTOCOL.md](BENCHMARK_PROTOCOL.md) for the full
reproducible seed-block, held-out evaluation, PID baseline, and uncertainty
protocol, and [docs/RESULTS.md](RESULTS.md) for publication evidence levels.

- At least 3 seeds per algorithm for comparisons; 5 preferred for final results.
- Report mean ± standard deviation (or min/max bands) across seeds.
- Identical seed sets across algorithms, identical initial-state distribution.
- Hold out a fixed set of evaluation seeds never used during training.
- Report hardware (CPU/GPU model) and wall-clock duration for every run.

## Evaluation mode

Checkpoints store network weights and the real/model/search step counters, not
the replay or rollout buffers. A resumed off-policy or model-based run refills
its buffer; its warm-up gates use the restored step counter so a trained learned
model is still used for planning.

`--eval` loads `<output-dir>/checkpoints/latest.pt`, runs the configured number
of episodes and never calls `run_episode()` or any optimizer. Greedy DQN, zero-
noise Gaussian policies and no root Dirichlet noise in MCTS are selected by the
deterministic flag. The checkpoint hash is unchanged, `summary.json` records
`"mode": "eval"`, and evaluation rows are written to `episodes.csv` without
overwriting the checkpoint. Training and evaluation settings are never mixed in
the same metric table.

## Validity checks before publishing a comparison

1. Unity bridge integration tests pass.
2. Seeded resets reproduce initial observations.
3. Reward components sum to the returned reward.
4. Catches satisfy every `CatchValidator` condition.
5. Step counters are consistent with the logged number of `step()` calls.
6. All algorithms were trained on the same environment version.

The Python-side checks for 1-5 run against the mock bridge in `pytest`. The
Unity-editor round-trip in step 1 and any real Unity training results still
require the Unity machine; see [Project status](../README.md#project-status).
