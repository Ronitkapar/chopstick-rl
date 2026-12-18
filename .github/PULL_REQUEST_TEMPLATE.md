## Summary

<!-- What does this PR change, and why? -->

## Related issue

<!-- Use "Closes #123" when the PR resolves an issue. -->

## Type of change

- [ ] Bug fix
- [ ] New feature
- [ ] Algorithm or training change
- [ ] Unity physics, scene or C# change
- [ ] Blender or generated asset change
- [ ] Documentation or tooling
- [ ] CI or dependency update

## Test plan

Check the boxes you actually ran. Do not mark a check you skipped.

- [ ] `uv run --project python ruff check .`
- [ ] `uv run --project python pytest python/tests -q`
- [ ] `uv run --project python python scripts/check_csharp_syntax.py`
- [ ] `uv run --project python python scripts/verify_setup.py`
- [ ] Unity compiled without errors (required for C# or scene changes)
- [ ] `Training.unity` ran in Play mode and the bridge check passed (required for bridge changes)
- [ ] `python/.venv/bin/python scripts/verify_assets.py` (required for Blender or asset changes)
- [ ] Mock training smoke run completed (for training changes)

Checks I did not run, and why:

## Honesty check

- [ ] This PR does not present a mock run as a real Unity training result.
- [ ] This PR does not commit `python/configs/local*.yaml`, run output, checkpoints or `Library/`.
- [ ] New or changed commands in the docs were run, or are marked as untested.
- [ ] Any performance claim, results table, or figure change updates `docs/results/index.yaml` and meets the evidence bar in `docs/RESULTS.md` (or N/A if no claims changed).

## AI assistance

<!-- Delete this section if no AI tool helped. -->

- Tool and what it changed:
- [ ] I reviewed and tested the output myself.

## Notes for the reviewer

<!-- Anything that needs a decision, a follow-up issue, or a tricky part of the diff. -->
