"""Common training/evaluation entry point for all seven algorithms.

Example:
    python -m chopstick_rl.training.train --algorithm ppo --config configs/ppo.yaml

Training and evaluation are deliberately separate code paths. ``--eval`` loads
a checkpoint and never calls an algorithm update method.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import subprocess
import sys
import time
from copy import deepcopy
from datetime import UTC, datetime
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import yaml
from torch.utils.tensorboard import SummaryWriter

from chopstick_rl.algorithms.alphazero import AlphaZeroAgent
from chopstick_rl.algorithms.base import BaseAgent
from chopstick_rl.algorithms.common import set_seed
from chopstick_rl.algorithms.dqn import DQNAgent
from chopstick_rl.algorithms.grpo import GRPOAgent
from chopstick_rl.algorithms.pets import PETSAgent
from chopstick_rl.algorithms.ppo import PPOAgent
from chopstick_rl.algorithms.reinforce import REINFORCEAgent
from chopstick_rl.algorithms.trpo import TRPOAgent
from chopstick_rl.environment.chopstick_env import ChopstickEnv
from chopstick_rl.environment.mock_unity import MockUnityBridge
from chopstick_rl.environment.unity_bridge import ACTION_SIZE

AGENTS: dict[str, type[BaseAgent]] = {
    "dqn": DQNAgent,
    "reinforce": REINFORCEAgent,
    "grpo": GRPOAgent,
    "trpo": TRPOAgent,
    "ppo": PPOAgent,
    "pets": PETSAgent,
    "alphazero": AlphaZeroAgent,
}
CONFIG_DIR = Path(__file__).resolve().parents[2] / "configs"
REPO_ROOT = Path(__file__).resolve().parents[3]


def utc_now() -> str:
    """Return an ISO-8601 UTC timestamp."""
    return datetime.now(UTC).isoformat()


def load_config(path: str | Path) -> dict[str, Any]:
    """Layer an algorithm config over the shared base config."""
    base = yaml.safe_load((CONFIG_DIR / "base.yaml").read_text(encoding="utf-8"))
    override = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    merged = deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key].update(value)
        else:
            merged[key] = value
    return merged


def make_agent(
    name: str, observation_dim: int, config: dict[str, Any], device: str
) -> BaseAgent:
    """Instantiate the requested algorithm."""
    if name not in AGENTS:
        raise ValueError(f"unknown algorithm: {name}; choose from {sorted(AGENTS)}")
    selected = torch.device(device)
    if selected.type == "xpu" and not torch.xpu.is_available():
        raise RuntimeError("--device xpu requested but torch.xpu.is_available() is False")
    if selected.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("--device cuda requested but torch.cuda.is_available() is False")
    return AGENTS[name](observation_dim, config.get("algorithm", {}), device=device)


def make_env(
    config: dict[str, Any], use_mock: bool, max_steps: int | None = None
) -> ChopstickEnv:
    """Create the shared environment (mock only for smoke runs)."""
    if use_mock:
        limit = int(
            max_steps
            or config.get("algorithm", {}).get("max_steps")
            or config["experiment"].get("max_episode_steps", 2000)
        )
        bridge = MockUnityBridge(
            seed=int(config["experiment"].get("seed", 42)), max_steps=limit
        )
        return ChopstickEnv(config=config, use_unity=False, bridge=bridge)
    return ChopstickEnv(config=config, use_unity=True)


def validate_agent_environment(
    name: str, agent: BaseAgent, env: ChopstickEnv
) -> None:
    """Reject an algorithm/config combination that cannot work together."""
    expected = agent.action_space_type
    actual = env.control_mode
    if expected != "unspecified" and expected != actual:
        raise ValueError(
            f"{name} requires environment.control_mode: {expected}, "
            f"but the resolved config uses {actual!r}. "
            f"Add `environment:\\n  control_mode: {expected}` to its YAML config."
        )
    action_count = getattr(agent, "action_count", None)
    environment_count = getattr(env.action_space, "n", None)
    if (
        action_count is not None
        and environment_count is not None
        and int(action_count) != int(environment_count)
    ):
        raise ValueError(
            f"{name} is configured for {action_count} actions, but the "
            f"environment exposes {environment_count}"
        )


def _json_safe(value: Any) -> Any:
    """Convert config values to JSON-serializable Python objects."""
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.generic):
        return value.item()
    return value


def config_hash(config: dict[str, Any]) -> str:
    """Stable hash of the fully resolved run configuration."""
    canonical = json.dumps(
        _json_safe(config), sort_keys=True, separators=(",", ":"), allow_nan=False
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def package_versions() -> dict[str, str]:
    """Best-effort installed versions for run provenance."""
    names = (
        "chopstick-rl",
        "torch",
        "numpy",
        "gymnasium",
        "pandas",
        "PyYAML",
        "matplotlib",
        "tensorboard",
    )
    versions: dict[str, str] = {}
    for name in names:
        try:
            versions[name] = version(name)
        except PackageNotFoundError:
            versions[name] = "not-installed"
    return versions


def git_metadata() -> dict[str, Any]:
    """Record the checkout revision when the run is executed inside git."""
    def run_git(*arguments: str) -> str | None:
        try:
            result = subprocess.run(
                ["git", *arguments],
                cwd=REPO_ROOT,
                check=True,
                capture_output=True,
                text=True,
                timeout=5,
            )
        except (OSError, subprocess.SubprocessError):
            return None
        return result.stdout.strip()

    status = run_git("status", "--porcelain")
    return {
        "commit": run_git("rev-parse", "HEAD"),
        "branch": run_git("rev-parse", "--abbrev-ref", "HEAD"),
        "dirty": None if status is None else bool(status),
    }


def _sum_column(data: pd.DataFrame, name: str) -> int:
    if name not in data.columns or data.empty:
        return 0
    return int(data[name].sum())


def _mean_column(data: pd.DataFrame, name: str) -> float:
    if name not in data.columns or data.empty:
        return 0.0
    return float(data[name].mean())


def summarize_rows(
    data: pd.DataFrame, algorithm: str, mode: str, seed: int, episodes: int
) -> dict[str, Any]:
    """Build the machine-readable summary for a training or evaluation run."""
    return {
        "algorithm": algorithm,
        "mode": mode,
        "seed": int(seed),
        "episodes": int(episodes),
        "recorded_episodes": len(data),
        "real_env_steps": _sum_column(data, "steps"),
        "model_sim_steps": _sum_column(data, "model_steps"),
        "search_sim_steps": _sum_column(data, "search_steps"),
        "mean_reward": _mean_column(data, "episode_reward"),
        "success_rate": _mean_column(data, "catch_success"),
        "mean_steps": _mean_column(data, "steps"),
        "mean_fuel_used": _mean_column(data, "fuel_used"),
        "mean_position_error": _mean_column(data, "position_error"),
        "mean_relative_velocity": _mean_column(data, "relative_velocity"),
    }


def evaluate_agent(
    agent: BaseAgent,
    env: ChopstickEnv,
    episodes: int,
    seed: int,
    max_steps: int,
    deterministic: bool,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Run a true non-updating evaluation and return episode rows and metrics."""
    result = agent.evaluate(
        env,
        episodes=episodes,
        seed=seed,
        max_steps=max_steps,
        deterministic=deterministic,
    )
    rows: list[dict[str, Any]] = []
    for index, detail in enumerate(result["episodes_detail"]):
        rows.append(
            {
                "episode": index,
                "algorithm": agent.name,
                "seed": int(detail["seed"]),
                "deterministic": bool(deterministic),
                **detail,
            }
        )
    data = pd.DataFrame(rows)
    return data, result


def run(args: argparse.Namespace) -> dict[str, Any]:
    """Execute a training or evaluation run and write its artifacts."""
    started_at = utc_now()
    started_clock = time.perf_counter()
    set_seed(int(args.seed))
    config = load_config(args.config)
    config["experiment"]["seed"] = int(args.seed)
    if args.max_steps is not None:
        if int(args.max_steps) <= 0:
            raise ValueError("--max-steps must be positive")
        config.setdefault("algorithm", {})["max_steps"] = int(args.max_steps)
    max_steps = int(
        config.get("algorithm", {}).get("max_steps")
        or config["experiment"].get("max_episode_steps", 2000)
    )
    episodes = int(
        args.episodes if args.episodes is not None else config["experiment"]["episodes"]
    )
    if episodes <= 0:
        raise ValueError("--episodes must be positive")
    checkpoint_every = int(
        args.checkpoint_every
        if args.checkpoint_every is not None
        else config["experiment"]["checkpoint_every_episodes"]
    )
    if checkpoint_every <= 0:
        raise ValueError("--checkpoint-every must be positive")
    config["experiment"]["checkpoint_every_episodes"] = checkpoint_every

    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    log_dir = Path(args.log_dir) if args.log_dir else output / "tensorboard"
    run_hash = config_hash(config)
    (output / "config.yaml").write_text(
        yaml.safe_dump(_json_safe(config), sort_keys=False), encoding="utf-8"
    )

    env: ChopstickEnv | None = None
    writer: SummaryWriter | None = None
    try:
        env = make_env(config, args.use_mock, max_steps=max_steps)
        obs_shape = env.observation_space.shape
        if obs_shape is None:
            raise ValueError("observation space must define a fixed shape")
        observation_dim = int(np.prod(obs_shape))
        agent = make_agent(args.algorithm, observation_dim, config, args.device)
        validate_agent_environment(args.algorithm, agent, env)

        checkpoint_path = output / "checkpoints" / "latest.pt"
        if args.resume and not checkpoint_path.is_file():
            raise FileNotFoundError(f"--resume requested but {checkpoint_path} is missing")
        if args.eval and not checkpoint_path.is_file():
            raise FileNotFoundError(
                f"--eval requires a checkpoint at {checkpoint_path}; train first"
            )
        if args.resume or args.eval:
            agent.load(checkpoint_path)

        rows: list[dict[str, Any]] = []
        if args.eval:
            data, evaluation = evaluate_agent(
                agent,
                env,
                episodes=episodes,
                seed=int(args.seed),
                max_steps=max_steps,
                deterministic=bool(args.eval_deterministic),
            )
            rows = data.to_dict(orient="records")
            summary = summarize_rows(data, args.algorithm, "eval", args.seed, episodes)
            summary.update(
                {
                    "deterministic": bool(args.eval_deterministic),
                    "checkpoint": str(checkpoint_path),
                    "checkpoint_total_steps": int(agent.total_steps),
                    "mean_reward": float(evaluation["mean_reward"]),
                    "success_rate": float(evaluation["success_rate"]),
                    "mean_steps": float(evaluation["mean_steps"]),
                }
            )
        else:
            writer = SummaryWriter(log_dir=str(log_dir))
            for episode in range(episodes):
                episode_seed = int(args.seed) + episode
                stats = agent.run_episode(
                    env,
                    seed=episode_seed,
                    explore=True,
                )
                row = {
                    "episode": episode,
                    "algorithm": args.algorithm,
                    "seed": episode_seed,
                    "base_seed": int(args.seed),
                    **stats,
                }
                rows.append(row)
                writer.add_scalar(
                    "episode/reward", float(stats["episode_reward"]), agent.total_steps
                )
                writer.add_scalar(
                    "episode/success",
                    float(stats.get("catch_success", False)),
                    agent.total_steps,
                )
                writer.add_scalar(
                    "episode/loss", float(stats.get("loss", 0.0)), agent.total_steps
                )
                writer.add_scalar("steps/real", int(agent.total_steps), episode)
                writer.add_scalar(
                    "steps/model", int(agent.model_steps), episode
                )
                writer.add_scalar(
                    "steps/search", int(agent.search_steps), episode
                )
                if (episode + 1) % checkpoint_every == 0:
                    agent.save(checkpoint_path)
                print(
                    f"[{args.algorithm}] episode {episode + 1}/{episodes} "
                    f"reward={stats['episode_reward']:.3f} "
                    f"success={stats.get('catch_success', False)}",
                    flush=True,
                )

            data = pd.DataFrame(rows)
            summary = summarize_rows(data, args.algorithm, "train", args.seed, episodes)
            summary["agent_total_steps"] = int(agent.total_steps)
            summary["model_steps"] = int(agent.model_steps)
            summary["search_steps"] = int(agent.search_steps)
            agent.save(checkpoint_path)

        finished_at = utc_now()
        elapsed = time.perf_counter() - started_clock
        summary.update(
            {
                "use_mock": bool(args.use_mock),
                "config_hash": run_hash,
                "started_at": started_at,
                "finished_at": finished_at,
                "elapsed_seconds": float(elapsed),
            }
        )
        data.to_csv(output / "episodes.csv", index=False)
        (output / "summary.json").write_text(
            json.dumps(_json_safe(summary), indent=2), encoding="utf-8"
        )
        metadata = {
            "algorithm": args.algorithm,
            "mode": "eval" if args.eval else "train",
            "seed": int(args.seed),
            "episodes": episodes,
            "max_steps": max_steps,
            "checkpoint_every_episodes": checkpoint_every,
            "eval_deterministic": bool(args.eval_deterministic),
            "use_mock": bool(args.use_mock),
            "device_requested": args.device,
            "device_resolved": str(agent.device),
            "config_path": str(Path(args.config).resolve()),
            "config_hash": run_hash,
            "resolved_config": str((output / "config.yaml").resolve()),
            "output_dir": str(output.resolve()),
            "log_dir": str(log_dir.resolve()),
            "started_at": started_at,
            "finished_at": finished_at,
            "elapsed_seconds": float(elapsed),
            "python": platform.python_version(),
            "platform": platform.platform(),
            "torch": torch.__version__,
            "cuda_available": bool(torch.cuda.is_available()),
            "xpu_available": bool(
                hasattr(torch, "xpu") and torch.xpu.is_available()
            ),
            "packages": package_versions(),
            "git": git_metadata(),
            "real_env_steps": int(summary["real_env_steps"]),
            "model_sim_steps": int(summary["model_sim_steps"]),
            "search_sim_steps": int(summary["search_sim_steps"]),
            "action_size": ACTION_SIZE,
            "observation_size": observation_dim,
            "command": getattr(args, "command", []),
        }
        (output / "run_metadata.json").write_text(
            json.dumps(_json_safe(metadata), indent=2), encoding="utf-8"
        )
        return summary
    finally:
        if writer is not None:
            writer.close()
        if env is not None:
            env.close()


def build_parser() -> argparse.ArgumentParser:
    """Define the shared CLI."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--algorithm", required=True, choices=sorted(AGENTS))
    parser.add_argument("--config", required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--episodes", type=int, default=None)
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--checkpoint-every", type=int, default=None)
    parser.add_argument("--output-dir", default="experiments/results/run")
    parser.add_argument("--log-dir", default=None)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--eval", action="store_true")
    parser.add_argument(
        "--eval-deterministic",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="use deterministic actions during --eval (default: true)",
    )
    parser.add_argument(
        "--use-mock",
        action="store_true",
        help="use the local mock bridge for smoke tests (never for reported results)",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI entry point."""
    arguments = list(sys.argv[1:] if argv is None else argv)
    args = build_parser().parse_args(arguments)
    args.command = [
        sys.executable,
        "-m",
        "chopstick_rl.training.train",
        *arguments,
    ]
    run(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
