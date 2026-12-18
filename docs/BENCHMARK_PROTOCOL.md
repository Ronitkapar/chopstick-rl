# Reproducible benchmark protocol

This protocol defines how to run, evaluate, and report live Unity benchmarks so
that results qualify as `reportable` or `strong` under
[the results and claims policy](RESULTS.md). For CLI flags and directory layouts,
see [the experiments guide](EXPERIMENTS.md).

## 1. Environment and provenance prerequisites

Before starting a benchmark sweep:

1. **Use live Unity.** Run against `Training.unity` in Unity `6000.3.29f1`
   (`environment.use_unity: true`). Runs with `--use-mock` or `--pid-use-mock` are
   `smoke` only and cannot be promoted to `reportable`.
2. **Start from a clean git revision.** Commit all code and YAML config changes
   first so `run_metadata.json` records `git.dirty: false` and a reproducible
   40-character `git.commit`.
3. **Verify environment versions.** Record the Unity editor/build version,
   `observation_version` (currently `2`, 36 floats; see
   [docs/ENVIRONMENT.md](ENVIRONMENT.md)), and the locked Python environment
   (`uv sync --frozen --project python`).
4. **Keep hyperparameters in YAML.** Layer algorithm configs over
   [`python/configs/base.yaml`](../python/configs/base.yaml) and confirm that every
   seed of the same algorithm produces the same `config_hash` (ignoring only
   `experiment.seed` when seeds differ, or recording each resolved `config.yaml`).
5. **Pass pre-run validity checks.** Run the Python unit/integration suite and the
   live Unity bridge check (`scripts/check_bridge.py`) on the target machine before
   launching long sweeps.

## 2. Seed allocation and held-out evaluation sets

`chopstick_rl.training.train` assigns each training episode `i` the seed
`base_seed + i` (for `i in 0 .. episodes - 1`). To prevent overlap between training
seeds and evaluation seeds, allocate disjoint seed blocks:

- **Minimum training seeds:** at least **3** training seeds per algorithm
  (**5** preferred for final published comparisons).
- **Identical seed sets across algorithms:** every compared algorithm must train
  on the exact same list of training base seeds and identical initial-state
  distribution.
- **Disjoint training blocks:** space training base seeds by at least
  `episodes` (for example, for 1,000-episode runs, use training base seeds
  `1000, 2000, 3000, 4000, 5000`).
- **Fixed held-out evaluation set:** reserve a disjoint seed block never used
  during training or hyperparameter tuning (for example, `100000` through `100049`
  for 50 held-out evaluation episodes).
- **Deterministic, non-updating evaluation:** evaluate every trained checkpoint on
  the held-out block with `--eval --eval-deterministic` so no optimizer step runs,
  no exploration noise is added, and checkpoint hashes remain unchanged:

```bash
# Example (requires live Unity with Training.unity in Play mode; untested without Unity):
# train 3 seeds of PPO against live Unity (1000 episodes each)
for seed in 1000 2000 3000; do
  uv run --project python python -m chopstick_rl.training.train \
    --algorithm ppo \
    --config python/configs/ppo.yaml \
    --seed "$seed" \
    --episodes 1000 \
    --output-dir "experiments/results/ppo_seed${seed}"
done

# Evaluate each checkpoint on the fixed 50-episode held-out seed block (100000..100049)
for seed in 1000 2000 3000; do
  mkdir -p "experiments/results/ppo_seed${seed}_eval/checkpoints"
  cp "experiments/results/ppo_seed${seed}/checkpoints/latest.pt" \
     "experiments/results/ppo_seed${seed}_eval/checkpoints/latest.pt"
  uv run --project python python -m chopstick_rl.training.train \
    --algorithm ppo \
    --config python/configs/ppo.yaml \
    --seed 100000 \
    --episodes 50 \
    --eval \
    --eval-deterministic \
    --output-dir "experiments/results/ppo_seed${seed}_eval"
done
```

Writing `--eval` outputs to a separate `<run>_eval` directory keeps the original
training provenance (`episodes.csv`, `summary.json`, `run_metadata.json`, and
`config.yaml`) intact inside `<run>` without overwriting it. `train.py --eval`
writes held-out `episodes.csv`, `summary.json`, `run_metadata.json`, and
`config.yaml` into `<run>_eval` alongside the copied `checkpoints/latest.pt`;
keep and archive both directories together. Never mix training rows and
`--eval` rows in the same summary table.

## 3. Sample accounting

Every published table and learning curve must report the three step counters
separately and never sum them into a single total:

| Counter | Source | Rule |
|---|---|---|
| `real_env_steps` | Live Unity `step()` transitions (`episodes.csv` `steps` sum) | Primary x-axis for all sample-efficiency plots and cross-algorithm comparisons. |
| `model_sim_steps` | Imagined transitions in PETS's learned dynamics model | Reported alongside `real_env_steps` and wall-clock time; never added to real steps. |
| `search_sim_steps` | Simulated transitions inside AlphaZero MCTS | Reported alongside `real_env_steps` and wall-clock time. GRPO group rollouts interact with Unity and remain `real_env_steps`. |

Every sample-efficiency figure must state in its axis label or caption which step
counter it plots (`real_env_steps` by default) and pair it with compute cost
(`wall_clock_seconds` and hardware).

## 4. PID baseline protocol

Every `reportable` or `strong` comparison must include the non-RL PID controller
(`chopstick_rl.evaluation.baselines.PIDBaseline`) evaluated on the **exact same
held-out seed block** against live Unity:

```bash
# Example (requires live Unity with Training.unity in Play mode; untested without Unity):
uv run --project python python -m chopstick_rl.evaluation.compare \
  --runs experiments/results/ppo_seed1000_eval \
         experiments/results/ppo_seed2000_eval \
         experiments/results/ppo_seed3000_eval \
  --output-dir experiments/results/comparison_heldout \
  --include-pid \
  --pid-seed 100000 \
  --pid-episodes 50
```

Rules for the PID baseline:

- Do **not** pass `--pid-use-mock` for reportable results.
- Match `--pid-seed` and `--pid-episodes` to the held-out evaluation block used
  for every RL algorithm (`100000` and `50` in the example above).
- Treat PID as a continuous-control and sample-cost reference (0 training steps),
  not as a learned RL algorithm.
- Include the PID row in every comparison table and summary figure.

## 5. Uncertainty and metric reporting

Compute summary statistics at the **seed level** (aggregate held-out episodes
within each run/seed first, then aggregate equally across seeds) so each training
seed is one independent sample regardless of episode count.
`chopstick_rl.evaluation.compare` implements this two-stage aggregation in
`comparison_summary.csv`, `comparison_summary.json` (`aggregation: "seed_level"`,
`ci_method: "student_t_95"`, `curve_band: "std"`), and the generated figures,
reporting `PIDBaseline` as a single deterministic reference run (`seeds = 1`) over
the held-out block:

- **Primary metrics:** held-out catch success rate (`catch_success` ->
  `success_rate`) and held-out mean episode return (`episode_reward` ->
  `mean_reward`).
- **Control & safety metrics:** mean `fuel_used`, `position_error`, and
  `relative_velocity`, plus total `real_env_steps`, `model_sim_steps`,
  `search_sim_steps` (emitted as `total_steps`, `total_model_steps`, and
  `total_search_steps`), and `wall_clock_seconds`.
- **Dispersion & uncertainty:**
  - Always report **mean ± standard deviation** across seeds (`seeds` /
    `n_seeds`), together with the **min–max range** (`min_reward`–`max_reward`,
    `min_success_rate`–`max_success_rate`) and exact `seeds` and
    `min_episodes_per_seed` / `max_episodes_per_seed`.
  - When `n_seeds >= 5`, also report a **95% confidence interval** across seeds
    (`ci95_reward` and `ci95_success_rate`, computed as Student-t 95% half-widths
    by `chopstick_rl.evaluation.compare`; state the method if using a bootstrap
    interval instead).
  - For learning curves against `real_env_steps`, plot the across-seed mean with a
    shaded ±1 std (or min–max / 95% CI) band and label the band in the legend
    (`plot_reward_curves` and `plot_success_rates` aggregate per-seed curves onto a
    shared `real_env_steps` grid and draw `mean ± 1 std` bands automatically when
    `seeds >= 2`).
- **No selective reporting:** include every completed or failed seed in the
  assigned seed set. If a seed crashes or diverges, record it rather than dropping
  it.

## 6. Artifact capture and indexing

To publish a `reportable` or `strong` result:

1. Hash each evaluated checkpoint:

   ```bash
   sha256sum experiments/results/ppo_seed*/checkpoints/latest.pt
   ```

2. Archive both the training run directories (`<run>`) and held-out evaluation
   directories (`<run>_eval`) — covering `config.yaml`, `run_metadata.json`,
   `summary.json`, `episodes.csv`, `comparison_summary.json`,
   `comparison_summary.csv`, and checkpoints — in an immutable release asset or
   external artifact store (do not commit raw `experiments/results/` directories to
   git).
3. Record a complete entry in [`docs/results/index.yaml`](results/index.yaml)
   following the required schema in [docs/RESULTS.md](RESULTS.md), including the
   exact reproduction commands, `config_hash`, `checkpoint_hashes`, hardware, and
   curated figure links.
4. Update the summary table in [docs/RESULTS.md](RESULTS.md) and (if promoting to
   the README) reference the entry ID in `README.md`.
5. Run the verification suite before opening the PR:

   ```bash
   uv run --project python pytest python/tests/unit/test_results_policy.py -q
   ```
