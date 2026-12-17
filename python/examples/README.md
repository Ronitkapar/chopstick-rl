# CHOPSTICK Python Examples

Minimal standalone scripts that exercise the public `chopstick` API without
importing internal training modules. See [docs/API.md](../../docs/API.md) for
the full environment contract and [docs/DEVELOPMENT.md](../../docs/DEVELOPMENT.md)
for local setup.

## Runnable examples

| Script | Purpose | Default backend | Requirements |
|---|---|---|---|
| [random_episode.py](random_episode.py) | Runs one or more random-action episodes and prints step diagnostics. | In-process mock (`use_unity=False`) | Python 3.11 or 3.12 with `uv sync --project python` (CPU-only; no Unity required). Pass `--unity` only when `Training.unity` is in Play mode in Unity 6000.3.29f1. |
| [custom_agent.py](custom_agent.py) | Minimal external agent (`RandomAgent`) using only `observation_space`, `action_space`, `reset`, and `step`. | In-process mock (`use_unity=False`) | Python 3.11 or 3.12 with `uv sync --project python` (CPU-only; no Unity required). |

## Running from the repository root

Linux and macOS:

```bash
python/.venv/bin/python python/examples/random_episode.py
python/.venv/bin/python python/examples/custom_agent.py
```

Windows PowerShell:

```powershell
python\.venv\Scripts\python.exe python/examples/random_episode.py
python\.venv\Scripts\python.exe python/examples/custom_agent.py
```

Pass `--unity` to `random_episode.py` only while the Unity `Training.unity`
scene is running in Play mode:

```bash
python/.venv/bin/python python/examples/random_episode.py --unity
```

## Long training runs vs. smoke tests

Long multi-episode training runs are intentionally kept out of doctests and
these minimal API scripts. Use the training CLI documented in
[docs/EXPERIMENTS.md](../../docs/EXPERIMENTS.md) for full runs, or run a fast
single-episode mock smoke check from `python/`:

```bash
cd python
.venv/bin/python -m chopstick_rl.training.train \
  --algorithm ppo --config configs/ppo.yaml \
  --use-mock --episodes 1 --max-steps 8 --output-dir /tmp/chopstick-smoke
```

Mock runs verify the API and training loop only; they do not represent Unity
physics results.

## Verification

CI executes both example scripts, the `chopstick` module doctests, and every
runnable Python snippet in the public markdown docs via:

```bash
uv run --project python pytest --doctest-modules python/chopstick python/tests/unit/test_docs_examples.py -q
```
