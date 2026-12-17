"""Executable verification for public docs snippets and ``python/examples/``."""

from __future__ import annotations

import importlib.util
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import chopstick
import gymnasium as gym
import numpy as np
import pytest
from chopstick_rl.algorithms.ppo import PPOAgent
from chopstick_rl.environment.chopstick_env import DISCRETE_ACTIONS, ChopstickEnv
from chopstick_rl.environment.mock_unity import MockUnityBridge

ROOT = Path(__file__).resolve().parents[3]
ILLUSTRATIVE_MARKER = "<!-- docs-test: illustrative -->"
PUBLIC_DOC_FILES = (
    ROOT / "README.md",
    *sorted((ROOT / "docs").glob("*.md")),
    ROOT / "python" / "examples" / "README.md",
)


@dataclass(frozen=True)
class DocSnippet:
    """One fenced Python block extracted from a public markdown file."""

    rel_path: str
    index: int
    line: int
    code: str
    illustrative: bool

    @property
    def label(self) -> str:
        return f"{self.rel_path}:L{self.line}"


def _extract_python_snippets(path: Path, root: Path = ROOT) -> tuple[list[DocSnippet], list[str]]:
    """Extract fenced ``python`` blocks and report malformed fences or markers."""
    rel_path = path.relative_to(root).as_posix() if path.is_relative_to(root) else path.name
    lines = path.read_text(encoding="utf-8").splitlines()
    snippets: list[DocSnippet] = []
    parse_errors: list[str] = []

    in_fence = False
    fence_is_python = False
    fence_illustrative = False
    fence_start_line = 0
    buffer: list[str] = []
    pending_marker_line: int | None = None

    for line_no, line in enumerate(lines, start=1):
        stripped = line.strip()
        if not in_fence:
            if stripped == ILLUSTRATIVE_MARKER:
                if pending_marker_line is not None:
                    parse_errors.append(
                        f"{rel_path}:L{pending_marker_line} (orphaned illustrative marker)"
                    )
                pending_marker_line = line_no
                continue

            if stripped.startswith("```"):
                info = stripped[3:].strip().lower()
                in_fence = True
                fence_is_python = info == "python"
                fence_illustrative = pending_marker_line is not None
                if not fence_is_python and pending_marker_line is not None:
                    parse_errors.append(
                        f"{rel_path}:L{pending_marker_line} (orphaned illustrative marker)"
                    )
                pending_marker_line = None
                fence_start_line = line_no
                buffer = []
                continue

            if stripped and pending_marker_line is not None:
                parse_errors.append(
                    f"{rel_path}:L{pending_marker_line} (orphaned illustrative marker)"
                )
                pending_marker_line = None
        else:
            if stripped == "```":
                if fence_is_python:
                    snippets.append(
                        DocSnippet(
                            rel_path=rel_path,
                            index=len(snippets) + 1,
                            line=fence_start_line,
                            code="\n".join(buffer) + "\n",
                            illustrative=fence_illustrative,
                        )
                    )
                in_fence = False
                fence_is_python = False
                fence_illustrative = False
                buffer = []
            elif fence_is_python:
                buffer.append(line)

    if in_fence:
        parse_errors.append(f"{rel_path}:L{fence_start_line} (unclosed code fence)")
    if pending_marker_line is not None:
        parse_errors.append(f"{rel_path}:L{pending_marker_line} (orphaned illustrative marker)")
    return snippets, parse_errors


def _collect_all_snippets() -> tuple[list[DocSnippet], list[str]]:
    all_snippets: list[DocSnippet] = []
    all_errors: list[str] = []
    for doc_path in PUBLIC_DOC_FILES:
        snippets, errors = _extract_python_snippets(doc_path)
        all_snippets.extend(snippets)
        all_errors.extend(errors)
    return all_snippets, all_errors


ALL_SNIPPETS, PARSE_ERRORS = _collect_all_snippets()
RUNNABLE_SNIPPETS = [snippet for snippet in ALL_SNIPPETS if not snippet.illustrative]


@pytest.mark.parametrize("snippet", RUNNABLE_SNIPPETS, ids=lambda s: s.label)
def test_markdown_python_snippet(snippet: DocSnippet) -> None:
    """Every runnable ``python`` snippet in public docs executes cleanly."""
    namespace: dict[str, Any] = {"__name__": "__doc_snippet__"}
    compiled = compile(snippet.code, snippet.label, "exec")
    exec(compiled, namespace)  # noqa: S102 - execute trusted repository docs snippets


def test_docs_separate_runnable_and_illustrative_snippets() -> None:
    """Public API docs include both runnable snippets and explicit illustrative markers."""
    assert not PARSE_ERRORS, f"markdown docs parse errors: {PARSE_ERRORS}"
    by_file: dict[str, list[DocSnippet]] = {}
    for snippet in ALL_SNIPPETS:
        by_file.setdefault(snippet.rel_path, []).append(snippet)

    for required_doc in ("docs/API.md", "docs/ENVIRONMENT.md"):
        doc_snippets = by_file.get(required_doc, [])
        assert any(not s.illustrative for s in doc_snippets), f"no runnable blocks in {required_doc}"
        assert any(s.illustrative for s in doc_snippets), f"no illustrative blocks in {required_doc}"


def test_extract_python_snippets_flags_unclosed_fence_and_orphan_marker(tmp_path: Path) -> None:
    """Malformed markdown fails loudly instead of silently skipping snippets."""
    unclosed = tmp_path / "unclosed.md"
    unclosed.write_text("```python\nimport chopstick\n", encoding="utf-8")
    _, unclosed_errors = _extract_python_snippets(unclosed, root=tmp_path)
    assert any("unclosed code fence" in err for err in unclosed_errors)

    orphan = tmp_path / "orphan.md"
    orphan.write_text(f"{ILLUSTRATIVE_MARKER}\nnot a fence\n", encoding="utf-8")
    _, orphan_errors = _extract_python_snippets(orphan, root=tmp_path)
    assert any("orphaned illustrative marker" in err for err in orphan_errors)


@pytest.mark.parametrize(
    ("script_path", "expected_output"),
    [
        ("python/examples/random_episode.py", "episode=0"),
        ("python/examples/custom_agent.py", "episode_reward"),
    ],
)
def test_example_scripts_run_with_mock(script_path: str, expected_output: str) -> None:
    """Shipped example scripts exit cleanly against the in-process mock."""
    result = subprocess.run(
        [sys.executable, str(ROOT / script_path)],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
        timeout=30,
    )
    assert expected_output in result.stdout


def test_make_and_gymnasium_wrapper_examples() -> None:
    """Both ``chopstick.make`` and ``gymnasium.make`` satisfy the documented contract."""
    env = chopstick.make("SuperHeavyCatch-v0", use_unity=False, render_mode="human")
    try:
        obs, info = env.reset(seed=42)
        assert obs.shape == (36,)
        assert obs.dtype == np.float32
        assert info["observation_version"] == 2

        step_result = env.step(env.action_space.sample())
        assert len(step_result) == 5
        next_obs, reward, terminated, truncated, step_info = step_result
        assert next_obs.shape == (36,)
        assert isinstance(reward, float)
        assert isinstance(terminated, bool)
        assert isinstance(truncated, bool)
        assert isinstance(step_info, dict)
        assert env.render() is None
    finally:
        env.close()

    wrapped = gym.make("SuperHeavyCatch-v0", use_unity=False)
    try:
        assert not isinstance(wrapped, ChopstickEnv)
        assert isinstance(wrapped.unwrapped, ChopstickEnv)
        obs, _ = wrapped.reset(seed=42)
        np.testing.assert_array_equal(wrapped.unwrapped.get_observation(), obs)
    finally:
        wrapped.close()


def test_custom_agent_example_continuous_and_discrete() -> None:
    """``RandomAgent`` from ``python/examples/custom_agent.py`` works in both modes."""
    example_path = ROOT / "python" / "examples" / "custom_agent.py"
    spec = importlib.util.spec_from_file_location("chopstick_custom_agent_example", example_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    for control_mode in ("continuous", "discrete"):
        env = chopstick.make(
            "SuperHeavyCatch-v0",
            use_unity=False,
            config={"environment": {"control_mode": control_mode}},
        )
        try:
            agent = module.RandomAgent(env.observation_space, env.action_space, seed=7)
            result = agent.train(env, total_timesteps=10, seed=7)
            assert result["steps"] == 10.0
            assert np.isfinite(result["episode_reward"])
        finally:
            env.close()


def test_documented_api_error_cases() -> None:
    """Error cases documented in ``docs/API.md`` raise the documented exceptions."""
    with pytest.raises(ValueError, match="render_mode"):
        chopstick.make("SuperHeavyCatch-v0", use_unity=False, render_mode="rgb_array")

    env = chopstick.make("SuperHeavyCatch-v0", use_unity=False)
    assert isinstance(env, ChopstickEnv)
    try:
        with pytest.raises(RuntimeError, match="reset"):
            env.get_observation()
        with pytest.raises(ValueError, match="unsupported reset options"):
            env.reset(seed=0, options={"initial_altitude": 250.0})

        env.reset(seed=0)
        with pytest.raises(ValueError, match="shape"):
            env.step([0.0] * 7)
        with pytest.raises(ValueError, match="non-finite"):
            env.step([float("nan")] + [0.0] * 7)
        with pytest.raises(ValueError, match="outside the continuous action space"):
            env.step([1.5] + [0.0] * 7)
    finally:
        env.close()

    discrete_env = chopstick.make(
        "SuperHeavyCatch-v0",
        use_unity=False,
        config={"environment": {"control_mode": "discrete"}},
    )
    try:
        assert isinstance(discrete_env.action_space, gym.spaces.Discrete)
        assert discrete_env.action_space.n == DISCRETE_ACTIONS
        discrete_env.reset(seed=0)
        with pytest.raises(TypeError, match="integer"):
            discrete_env.step(1.0)
        with pytest.raises(ValueError, match="discrete action"):
            discrete_env.step(DISCRETE_ACTIONS)
    finally:
        discrete_env.close()


def test_training_smoke_variant_single_episode_tiny_network() -> None:
    """Fast single-episode smoke training check kept separate from long runs."""
    env = chopstick.make(
        "SuperHeavyCatch-v0",
        use_unity=False,
        bridge=MockUnityBridge(seed=7, max_steps=6),
    )
    try:
        agent = PPOAgent(
            observation_dim=36,
            config={
                "max_steps": 6,
                "hidden_sizes": (16, 16),
                "epochs": 1,
                "minibatch_size": 4,
            },
        )
        stats = agent.run_episode(env, seed=7)
        assert stats["steps"] > 0
        assert np.isfinite(stats["episode_reward"])
        assert agent.total_steps == stats["steps"]
    finally:
        env.close()
