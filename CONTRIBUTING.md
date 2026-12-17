# Contributing to CHOPSTICK

Thanks for looking at CHOPSTICK. This project has three parts:

- `unity/Chopstick/` — the Unity 6 simulation, written in C#.
- `blender/` — the source models and the scripts that generate the FBX assets.
- `python/` — the Gymnasium environment, seven RL algorithms, training and evaluation.

By taking part you agree to follow the [Code of Conduct](CODE_OF_CONDUCT.md).

## Start by running it

Read the [README](README.md) and [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)
before you change code. Run one mock episode and, if you can, open the Unity
scene. Write down what breaks, what confuses you, and what is slow.

```bash
cd python
.venv/bin/python -m chopstick_rl.training.train \
  --algorithm ppo --config configs/ppo.yaml \
  --use-mock --episodes 1 --output-dir /tmp/chopstick-smoke
```

The mock server speaks the Unity protocol without the editor. A mock run checks
the training loop and logging. It does not prove that the policy learned the
Unity task.

Then look at the [`help wanted`](https://github.com/darshi1337/chopstick-rl/issues?q=is%3Aissue+is%3Aopen+label%3A%22help+wanted%22)
and [`good first issue`](https://github.com/darshi1337/chopstick-rl/issues?q=is%3Aissue+is%3Aopen+label%3A%22good+first+issue%22)
lists. A useful issue names the files it touches and what "done" means.

## Your first contribution

New here? Start with the [`first-timers-only`](https://github.com/darshi1337/chopstick-rl/issues?q=is%3Aissue+is%3Aopen+label%3Afirst-timers-only)
list. Each one stays small. A maintainer will guide your first PR.

What the labels mean:

- **`first-timers-only`** — reserved for first-time contributors. Regulars stay off this list.
- **`good first issue`** — self-contained, no deep context needed, about an evening of work.
- **`help wanted`** — real work that assumes some comfort with the codebase.
- **`python`, `unity`, `blender`** — the main area the issue touches.
- **`training`, `environment`, `assets`** — the narrower subsystem.

### Claiming an issue

Comment on the issue. A maintainer assigns it to you, so two people do not write
the same patch. If seven days pass with no draft PR and no update, the issue
opens again. That judges nothing about you. It keeps a quiet claim from blocking
the next person. If you need more time, say so. The issue stays yours.

One issue per PR. Do not start work on an issue that another person owns.

If no issue fits, open a feature request first. Explain what you want to change
before you write the patch. This matters most for changes to the observation
contract, the action space, or the bridge protocol.

Stuck halfway? Open a draft PR and ask. A clear question on a half-finished
branch is easier to help with than a silent stall.

## Getting set up

You need **Python 3.11 or 3.12** (CI uses 3.12.14) and **uv 0.4 or newer**. Most work does
not need Unity or Blender. Both are optional.

```bash
uv python install 3.12.14
uv sync --project python
python/.venv/bin/python scripts/verify_setup.py
```

Windows PowerShell equivalents are in the [development guide](docs/DEVELOPMENT.md#local-setup). Use
`python\.venv\Scripts\python.exe` in place of `python/.venv/bin/python`.

You do **not** need a GPU. The locked PyTorch build is CPU-only. Tests, mock
training and evaluation all run on a CPU. Real Unity training runs faster on a
GPU, but a GPU is not required to contribute.

### Unity

Install Unity **6000.3.29f1** through Unity Hub. Open `unity/Chopstick` and wait
for the import and compile to finish. The generated scenes, materials and
`ScriptableObject` configs are committed, so the project opens ready to play.

The scene files are generated. If you change scene structure, change
`ChopstickSceneBuilder.cs` and run **Chopstick > 2. Build Training Scene** or
**Build Visualization Scene**. Do not hand-edit a generated scene and leave the
builder out of sync.

Unity Editor work is optional for Python-only changes. Say in the PR text if you
could not open Unity.

### Blender

Install Blender 4.x if you change a model. Rebuild the assets from the
repository root:

```bash
python/.venv/bin/python scripts/build_assets.py --blender /path/to/blender
python/.venv/bin/python scripts/verify_assets.py
```

The source `.blend` files live in `blender/rocket/`, `blender/tower/` and
`blender/environment/`. The generated FBX and PNG files are committed because
Unity imports them directly.

## Before opening a PR

Run these checks from the repository root:

```bash
uv run --project python ruff check .
uv run --project python pytest python/tests -q
uv run --project python python scripts/check_csharp_syntax.py
uv run --project python python scripts/verify_setup.py
```

If you changed Blender assets, also run:

```bash
python/.venv/bin/python scripts/verify_assets.py
```

If you changed the bridge or C# simulation, open Unity, enter Play mode with
`Training.unity`, and run the live bridge check in a second terminal:

```bash
python/.venv/bin/python scripts/check_bridge.py --host 127.0.0.1 --port 55001
```

`check_bridge.py` reads `python/configs/local_remote.yaml` by default when that
file exists. Pass `--host` and `--port` to override it.

### What CI runs

CI runs on Ubuntu with Python 3.12.14:

- `ruff check .`
- the full `pytest` suite, including the mock UDP bridge integration tests
- the C# structural check
- the Python foundation check
- a workflow syntax check
- CodeQL, dependency review and a secret scan

CI **does not** run Unity or Blender. Hosted runners have no Unity license and
no Blender install. If your change touches C#, scenes or assets, run those
checks locally and say what you ran in the PR text.

A maintainer merges only after the checks pass. On your first PR, CI may wait
for a maintainer to approve the run. A workflow that stays at "pending" is
normal. It is not a failure of your patch.

PRs also pass a star gate: the author must star the repository before the
`Author starred the repo` check turns green. Bot accounts are exempt. The gate
reads the repository's public stargazer list, so a private profile still
passes. If the check is red, star the repository, then push a commit or reopen
the PR.

## Code style

- Python uses 4-space indentation, type hints where they add clarity, and a
  100-character line limit. Ruff enforces the lint rules.
- C# follows the existing Unity style. Keep physics constants in
  `ScriptableObject` configs, not in scene-only values.
- Do not add a comment that repeats what the code says. Add a comment only when
  the reason is not clear from reading the code.
- Keep changes narrow. A bug fix should not carry an unrelated refactor.
- Prefer the patterns already in the repository over a new abstraction for a
  one-off need.
- Do not commit generated run output. `runs/`, checkpoints, experiment results
  and `python/configs/local*.yaml` are ignored for a reason.

## Generated files and large assets

- Commit the `.meta` file with every Unity asset. A missing `.meta` file breaks
  references for everyone else.
- Commit FBX and texture changes together with the Blender source change that
  produced them.
- Do not commit `unity/Chopstick/Library/`, `Temp/`, `Logs/`, `python/.venv/`,
  `python/dist/` or `experiments/results/*` run folders.
- Do not commit a Unity scene by hand if the scene builder can produce it.

## Commit messages

Use a Conventional Commits subject:

```text
fix: keep bridge step indexes monotonic
feat: add wind gust schedule to episode config
docs: explain CPU-only training
test: cover discrete action mapping
```

The changelog sync reads `feat:`, `fix:`, `perf:` and `security:` commits. Other
types are welcome but stay out of the changelog. Use the body for details and the
issue reference. Keep the subject short and in the imperative mood.

Do not edit `CHANGELOG.md` in a normal PR. The `[Unreleased]` section is
generated, and maintainers edit versioned sections at release time. Describe
the change in the PR text instead.

## AI-assisted contributions

AI tools are allowed. You are responsible for the patch you send.

- Say in the PR text which tool helped and what it changed. One line is enough.
- Run the checks yourself. Do not send code you cannot explain or debug.
- Review generated tests, docs and assets like any other change.
- Do not let a tool add a dependency, a network call, a permission or an asset
  without saying so.
- A generated PR that ignores this guide may be closed without review.

If you use a coding agent, give it this guide and [docs/DEVELOPMENT.md](docs/DEVELOPMENT.md).

## Reporting bugs and requesting features

Use the forms under [`.github/ISSUE_TEMPLATE/`](.github/ISSUE_TEMPLATE/). The bug
form asks for your OS, Python version, Unity version and the command you ran.
Include the smallest reproduction you can.

For setup questions, use
[Q&A discussions](https://github.com/darshi1337/chopstick-rl/discussions/categories/q-a).
For security reports, follow [SECURITY.md](SECURITY.md). Do not open a public
issue for a vulnerability.

## What gets reviewed

CHOPSTICK welcomes contributions year-round, including during
[Hacktoberfest](https://hacktoberfest.com/). The same bar applies either way:

- **Reviewed** — bug fixes, tests, algorithm improvements, physics corrections,
  asset fixes and documentation that adds a fact or fixes an error.
- **Closed without review** — whitespace-only reformatting, unasked dependency
  bumps, and README edits that reword working prose without adding facts.

Quality over count. One tested fix is worth more than four cosmetic PRs.

## Reviewer and maintainer ladder

Roles build on trust and a record of good work. There is no fixed count and no
application form. A maintainer invites you when the fit is clear.

| Role | What you do | How you get there |
| --- | --- | --- |
| Contributor | Send scoped PRs, report reproducible bugs, improve docs | A merged PR |
| Regular | Review other PRs, triage issues, answer questions | A few merged PRs and useful review comments |
| Reviewer | Approve or request changes in an area you know | Sustained, careful review as a Regular |
| Maintainer | Merge, cut releases, set direction, handle security reports | Invited by an existing maintainer |

Review the change, not the person. Say what blocks a merge and what is only a
suggestion.

Current maintainer: [@darshi1337](https://github.com/darshi1337).
