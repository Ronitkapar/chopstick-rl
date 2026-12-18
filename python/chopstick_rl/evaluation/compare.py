"""Build cross-run comparison tables and figures from episode CSVs.

Example:
    python -m chopstick_rl.evaluation.compare \
        --runs ../experiments/results/ppo_seed1 ../experiments/results/ppo_seed2 \
        --output-dir ../experiments/results/comparison
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import pandas as pd

from chopstick_rl.environment.chopstick_env import ChopstickEnv
from chopstick_rl.evaluation.baselines import PIDBaseline
from chopstick_rl.evaluation.metrics import load_episodes, summarize
from chopstick_rl.visualization.plots import (
    plot_catch_accuracy,
    plot_reward_curves,
    plot_success_rates,
    plot_summary,
)


def run_pid_baseline(
    *,
    episodes: int = 5,
    seed: int = 1000,
    max_steps: int = 2000,
    use_mock: bool = False,
    host: str = "127.0.0.1",
    port: int = 55001,
) -> list[dict[str, Any]]:
    """Evaluate the PID reference controller in the shared environment."""
    config = {
        "environment": {
            "control_mode": "continuous",
            "unity_host": host,
            "unity_port": int(port),
        }
    }
    env = ChopstickEnv(config=config, use_unity=not use_mock)
    try:
        baseline = PIDBaseline({"max_steps": int(max_steps)})
        return baseline.run_episodes(env, episodes=episodes, seed=seed)
    finally:
        env.close()


def compare_runs(
    run_paths: list[str | Path],
    output_dir: str | Path,
    *,
    pid_rows: list[dict[str, Any]] | None = None,
    window: int = 10,
    curve_band: str = "std",
) -> dict[str, Any]:
    """Load runs, aggregate statistics and write every comparison artifact."""
    runs = [Path(path).resolve() for path in run_paths]
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)

    episodes = load_episodes(runs)
    if pid_rows:
        pid_frame = pd.DataFrame(pid_rows)
        if "run_id" not in pid_frame.columns:
            pid_frame["run_id"] = "pid"
        episodes = pd.concat([episodes, pid_frame], ignore_index=True)
    if episodes.empty:
        raise ValueError("comparison has no episodes")

    summary = summarize(episodes)
    episodes_path = output / "comparison_episodes.csv"
    summary_path = output / "comparison_summary.csv"
    episodes.to_csv(episodes_path, index=False)
    summary.to_csv(summary_path, index=False)

    plot_paths = {
        "reward": plot_reward_curves(episodes, output, band=curve_band),
        "success": plot_success_rates(episodes, output, window=window, band=curve_band),
        "catch_accuracy": plot_catch_accuracy(episodes, output),
        "summary": plot_summary(summary, output),
    }
    summary_records = [
        {key: (None if pd.isna(value) else value) for key, value in record.items()}
        for record in summary.to_dict(orient="records")
    ]
    report = {
        "runs": [str(path) for path in runs],
        "total_episodes": len(episodes),
        "algorithms": sorted(str(value) for value in episodes["algorithm"].unique()),
        "include_pid": bool(pid_rows),
        "window": int(window),
        "aggregation": "seed_level",
        "ci_method": "student_t_95",
        "curve_band": curve_band,
        "summary": summary_records,
        "plots": {name: str(path) for name, path in plot_paths.items()},
    }
    report_path = output / "comparison_summary.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return {
        "episodes": episodes_path,
        "summary": summary_path,
        "report": report_path,
        "plots": plot_paths,
        "data": summary,
    }


def build_parser() -> argparse.ArgumentParser:
    """Define the comparison CLI."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--runs",
        nargs="+",
        required=True,
        help="run directories containing episodes.csv",
    )
    parser.add_argument(
        "--output-dir", default="experiments/results/comparison"
    )
    parser.add_argument("--window", type=int, default=10)
    parser.add_argument(
        "--curve-band",
        choices=("std", "ci95", "minmax"),
        default="std",
        help="uncertainty band rendered on across-seed learning curves",
    )
    parser.add_argument(
        "--include-pid",
        action="store_true",
        help="run the non-RL PID baseline and include it in the comparison",
    )
    parser.add_argument("--pid-episodes", type=int, default=5)
    parser.add_argument("--pid-seed", type=int, default=1000)
    parser.add_argument("--pid-max-steps", type=int, default=2000)
    parser.add_argument("--pid-host", default="127.0.0.1")
    parser.add_argument("--pid-port", type=int, default=55001)
    parser.add_argument(
        "--pid-use-mock",
        action="store_true",
        help="run the PID baseline against the mock bridge (smoke tests only)",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI entry point."""
    args = build_parser().parse_args(argv)
    pid_rows = None
    if args.include_pid:
        pid_rows = run_pid_baseline(
            episodes=args.pid_episodes,
            seed=args.pid_seed,
            max_steps=args.pid_max_steps,
            use_mock=args.pid_use_mock,
            host=args.pid_host,
            port=args.pid_port,
        )
    result = compare_runs(
        args.runs,
        args.output_dir,
        pid_rows=pid_rows,
        window=args.window,
        curve_band=args.curve_band,
    )
    print(result["data"].to_string(index=False))
    print(f"\nWrote comparison to {Path(args.output_dir).resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
