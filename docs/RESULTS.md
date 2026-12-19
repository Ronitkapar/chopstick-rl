# Results and claims policy

CHOPSTICK separates software checks from scientific evidence. Passing tests against
the mock dynamics model proves that the training loop and logging run; it does not
show that a policy can catch a booster in Unity.

This document defines the evidence levels, the minimum metadata required for any
published result, when figures may appear in the [README](../README.md), and how
results are indexed in [`docs/results/index.yaml`](results/index.yaml). For the
experimental procedure itself, see the [benchmark protocol](BENCHMARK_PROTOCOL.md)
and the [experiments guide](EXPERIMENTS.md).

## Evidence levels

Every run, table, or plot referenced in this repository falls into one of four
tiers:

| Level | Requirements | Allowed use |
|---|---|---|
| `smoke` | Mock bridge (`--use-mock` / `--pid-use-mock`), unit tests, or single-episode wiring checks. | Correctness and CI only. Never cited as benchmark or training performance; never placed in README tables or comparison plots. |
| `preliminary` | Live Unity (`use_unity: true`), single seed, partial seed set, or evaluation without a disjoint held-out seed set. | Exploratory notes in issues, PRs, or explicitly labeled preliminary entries in `docs/results/index.yaml`. Never promoted to headline README claims or cross-algorithm ranking plots. |
| `reportable` | Live Unity (`use_unity: true`), clean git revision, multi-seed training (at least 3 seeds; 5 preferred) with identical seed sets across algorithms, deterministic `--eval` on a fixed disjoint held-out seed set, PID baseline on the same held-out set, separate sample counters, uncertainty reporting, and all required provenance fields. | Eligible for README summary tables, published comparison figures, and cross-algorithm claims. |
| `strong` | Meets every `reportable` requirement and has been independently reproduced from the documented `command` and `run_manifests` on a clean checkout or separate machine within reported uncertainty. | Highest-confidence benchmark claims and reference baselines. |

## Publication rules

1. **No claim without an entry.** Every public performance claim, metric table, or
   comparison figure in [`README.md`](../README.md) must map to a `reportable` or
   `strong` entry in [`docs/results/index.yaml`](results/index.yaml).
2. **Keep unverified experiments out of the README.** Local runs, single-seed Unity
   tests, and mock smoke runs stay out of `README.md`. Raw outputs under
   `experiments/results/` are gitignored and rejected by CI.
3. **Show all seeds and the baseline.** A published comparison plot or table must
   aggregate every assigned seed and include the non-RL PID baseline evaluated on
   the same held-out seed set. Never cherry-pick the best seed or worker.
4. **Never mix step types or modes.** Keep `real_env_steps`, `model_sim_steps`,
   and `search_sim_steps` separate, and never combine training-episode rows with
   `--eval` rows in the same table.
5. **Update the index and checklist in the same PR.** Any PR that adds, changes, or
   removes a performance claim or figure must update
   [`docs/results/index.yaml`](results/index.yaml) and complete the claim-change
   check in [`.github/PULL_REQUEST_TEMPLATE.md`](../.github/PULL_REQUEST_TEMPLATE.md).
   The automated check in
   [`python/tests/unit/test_results_policy.py`](../python/tests/unit/test_results_policy.py)
   enforces schema validity and README consistency in CI.

## Minimum fields for a published result

Each entry in [`docs/results/index.yaml`](results/index.yaml) must record the
provenance fields below. Most values come directly from `run_metadata.json`,
`summary.json`, and `comparison_summary.json` produced by the training and
comparison CLIs.

| Field | Required content |
|---|---|
| `id` | Unique lowercase slug (for example, `unity-v01-ppo-vs-pid`). |
| `title` | Short factual title for the result or comparison. |
| `claim_summary` | One-sentence statement of what the entry supports. |
| `evidence_level` | One of `smoke`, `preliminary`, `reportable`, `strong`. |
| `use_mock` | Boolean (`false` required for `preliminary`, `reportable`, and `strong`). |
| `code_revision` | Full 40-character git commit SHA (from a clean tree for `reportable` and `strong`). |
| `config_hash` | 64-character SHA-256 hex digest of the resolved config (`run_metadata.json` -> `config_hash`). |
| `seeds` | Object with `train` (list of unique training base seeds), `eval_held_out` (list of unique held-out evaluation seeds), and `train_episodes_per_seed` (positive integer). For `reportable` and `strong`, `train` has at least 3 seeds and all training episode seeds (`base_seed + i`) are disjoint from `eval_held_out`. |
| `environment_version` | Object with `unity` (for example, `6000.3.29f1`), `observation_version` (currently `2`), and `chopstick_rl` package version. |
| `hardware` | Object with `cpu`, `gpu` (or `"none"`), `os`, and `wall_clock_seconds`. |
| `run_manifests` | Non-empty list of strict repo-relative paths or `{url, sha256}` mappings covering `run_metadata.json`, `summary.json`, `config.yaml`, and `comparison_summary.json` (every URL manifest reference must include a 64-character `sha256` digest; for `reportable`/`strong`, all four files must be covered individually or via `contains` on a SHA-256-pinned archive object). |
| `checkpoint_hashes` | Mapping of checkpoint identifier (for example, `ppo_seed1000/latest.pt`) to its 64-character SHA-256 hex digest (`sha256sum` / `Get-FileHash`). |
| `command` | Exact command(s) used to run training, held-out `--eval`, and `chopstick_rl.evaluation.compare`. |
| `figures` | List of curated figure paths or immutable URLs linked from the entry (may be empty if the entry reports tables only). |
| `pid_baseline` | Required for `reportable` and `strong`: held-out `seed`, `episodes`, `use_mock: false`, and manifest reference for the PID controller run on the same held-out set. |
| `reproduced_by` | Required for `strong`: independent reproduction reference (issue/PR/archive link, hardware, and date). |

## Curated results index

The machine-readable registry lives at
[`docs/results/index.yaml`](results/index.yaml).

**Current status:** No live Unity training results have been published yet
(`results: []`). All current automated checks are `smoke`-level runs against the
local mock bridge.

When a `reportable` or `strong` result is added:

1. Add the validated entry to [`docs/results/index.yaml`](results/index.yaml).
2. Add a row to the table below linking the entry ID, evidence level, algorithms,
   held-out summary, manifests, and figures.
3. Reference the entry ID in [`README.md`](../README.md) with
   `<!-- result: <id> -->` next to any summary table or figure derived from it, and
   update `readme_status` in `docs/results/index.yaml`.

| ID | Evidence level | Algorithms | Held-out summary | Manifests & figures |
|---|---|---|---|---|
| *(none published yet)* | — | — | No live Unity results claimed. | See [`docs/results/index.yaml`](results/index.yaml). |

## Reproducing a published table

Given an entry in [`docs/results/index.yaml`](results/index.yaml):

1. Check out the recorded `code_revision` on a machine with the matching Unity
   version (`environment_version.unity`) and install locked Python dependencies:

   ```bash
   git checkout <code_revision>
   uv sync --frozen --project python
   ```

2. Verify any downloaded checkpoints against `checkpoint_hashes`:

   ```bash
   sha256sum <path-to-checkpoint.pt>
   ```

3. Run the recorded `command` to execute held-out `--eval` and rebuild the
   comparison table (`comparison_summary.csv` and `comparison_summary.json`) from
   the manifests.
4. Confirm that `run_metadata.json` reports the same `config_hash`,
   `observation_size`, and `use_mock: false`, and compare the regenerated held-out
   metrics against the published summary and uncertainty intervals.
