"""Tests for metrics, plots, the PID baseline and the training CLI."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml
from chopstick_rl.evaluation.baselines import PIDBaseline
from chopstick_rl.evaluation.compare import main as compare_main
from chopstick_rl.evaluation.metrics import learning_curve_stats, success_by_step, summarize
from chopstick_rl.visualization.plots import (
    _plot_seeded_curve,
    plot_reward_curves,
    plot_success_rates,
    plot_summary,
)

ROOT = Path(__file__).resolve().parents[3]


def sample_episodes() -> pd.DataFrame:
    """Synthetic episode data for two algorithms."""
    rows = []
    for algorithm, rewards in (("ppo", [1.0, 2.0, 3.0]), ("dqn", [0.0, 1.0, 2.0])):
        for episode, reward in enumerate(rewards):
            rows.append(
                {
                    "algorithm": algorithm,
                    "seed": 42,
                    "episode": episode,
                    "episode_reward": reward,
                    "catch_success": float(reward > 0.0),
                    "steps": 10,
                    "position_error": 1.0,
                    "relative_velocity": 2.0,
                }
            )
    return pd.DataFrame(rows)


def test_summary_statistics() -> None:
    """Summary aggregates reward, success and step counts per algorithm."""
    summary = summarize(sample_episodes()).set_index("algorithm")
    assert summary.loc["ppo", "mean_reward"] == 2.0
    assert summary.loc["dqn", "success_rate"] == pytest.approx(2 / 3)
    assert summary.loc["ppo", "total_steps"] == 30
    assert summary.loc["ppo", "seeds"] == 1
    assert summary.loc["ppo", "min_reward"] == 2.0
    assert summary.loc["ppo", "max_reward"] == 2.0
    assert pd.isna(summary.loc["ppo", "ci95_reward"])


def test_summary_aggregates_equally_across_seeds_with_minmax_and_ci95() -> None:
    """Seed means receive equal weight even when episode counts differ across seeds."""
    rows: list[dict[str, object]] = []
    # Seed 1000 has 1 episode (reward=0, success=0); seeds 2000..5000 have 3 episodes each.
    seed_specs = [
        (1000, [0.0], [0.0]),
        (2000, [10.0, 10.0, 10.0], [1.0, 1.0, 1.0]),
        (3000, [20.0, 20.0, 20.0], [1.0, 1.0, 0.0]),
        (4000, [30.0, 30.0, 30.0], [1.0, 1.0, 1.0]),
        (5000, [40.0, 40.0, 40.0], [1.0, 0.0, 0.0]),
    ]
    for base_seed, rewards, catches in seed_specs:
        for episode, (reward, success) in enumerate(zip(rewards, catches, strict=True)):
            rows.append(
                {
                    "algorithm": "ppo",
                    "base_seed": base_seed,
                    "seed": base_seed + episode,
                    "episode": episode,
                    "episode_reward": reward,
                    "catch_success": success,
                    "steps": 10,
                }
            )
    summary = summarize(pd.DataFrame(rows)).set_index("algorithm")
    expected_seed_rewards = np.array([0.0, 10.0, 20.0, 30.0, 40.0])
    expected_seed_success = np.array([0.0, 1.0, 2.0 / 3.0, 1.0, 1.0 / 3.0])
    # t_{0.975, df=4} = 2.776445
    t_crit_df4 = 2.776445

    assert summary.loc["ppo", "seeds"] == 5
    assert summary.loc["ppo", "episodes"] == 13
    assert summary.loc["ppo", "min_episodes_per_seed"] == 1
    assert summary.loc["ppo", "max_episodes_per_seed"] == 3
    assert summary.loc["ppo", "mean_reward"] == pytest.approx(20.0)
    assert summary.loc["ppo", "min_reward"] == pytest.approx(0.0)
    assert summary.loc["ppo", "max_reward"] == pytest.approx(40.0)
    assert summary.loc["ppo", "std_reward"] == pytest.approx(
        float(expected_seed_rewards.std(ddof=1))
    )
    assert summary.loc["ppo", "ci95_reward"] == pytest.approx(
        t_crit_df4 * float(expected_seed_rewards.std(ddof=1)) / np.sqrt(5.0),
        rel=1e-5,
    )
    assert summary.loc["ppo", "success_rate"] == pytest.approx(float(expected_seed_success.mean()))
    assert summary.loc["ppo", "min_success_rate"] == pytest.approx(0.0)
    assert summary.loc["ppo", "max_success_rate"] == pytest.approx(1.0)
    assert summary.loc["ppo", "ci95_success_rate"] == pytest.approx(
        t_crit_df4 * float(expected_seed_success.std(ddof=1)) / np.sqrt(5.0),
        rel=1e-5,
    )


def test_plots_are_written(tmp_path: Path) -> None:
    """Each figure is saved as a non-empty PNG."""
    episodes = sample_episodes()
    paths = [
        plot_reward_curves(episodes, tmp_path),
        plot_success_rates(episodes, tmp_path),
        plot_summary(summarize(episodes), tmp_path),
    ]
    for path in paths:
        assert path.is_file() and path.stat().st_size > 1000


def test_pid_baseline_act() -> None:
    """PID emits eight bounded controls."""
    observation = np.array([0.18, 5.0, 0.0, 0, -0.01, 0, *([0.0] * 30)], dtype=np.float32)
    action = PIDBaseline().act(observation)
    assert action.shape == (8,)
    assert 0.0 <= action[0] <= 1.0
    assert np.all(action[1:] >= -1.0) and np.all(action[1:] <= 1.0)


def test_training_cli_smoke_and_artifacts(tmp_path: Path) -> None:
    """The shared CLI runs one mock episode and writes complete run artifacts."""
    from chopstick_rl.training.train import main

    config = yaml.safe_load((ROOT / "python" / "configs" / "ppo.yaml").read_text(encoding="utf-8"))
    config["algorithm"]["max_steps"] = 5
    config["algorithm"]["minibatch_size"] = 4
    config_path = tmp_path / "ppo_short.yaml"
    config_path.write_text(yaml.safe_dump(config), encoding="utf-8")
    output = tmp_path / "run"
    log_dir = tmp_path / "tensorboard"
    assert main(
        [
            "--algorithm",
            "ppo",
            "--config",
            str(config_path),
            "--episodes",
            "1",
            "--max-steps",
            "4",
            "--checkpoint-every",
            "1",
            "--log-dir",
            str(log_dir),
            "--use-mock",
            "--output-dir",
            str(output),
        ]
    ) == 0
    assert (output / "episodes.csv").is_file()
    assert (output / "summary.json").is_file()
    assert (output / "config.yaml").is_file()
    assert (output / "run_metadata.json").is_file()
    assert (output / "checkpoints" / "latest.pt").is_file()
    assert log_dir.is_dir()
    summary = json.loads((output / "summary.json").read_text(encoding="utf-8"))
    metadata = json.loads((output / "run_metadata.json").read_text(encoding="utf-8"))
    assert summary["mode"] == "train"
    assert summary["real_env_steps"] > 0
    assert summary["episodes"] == 1
    assert summary["use_mock"] is True
    assert len(summary["config_hash"]) == 64
    assert metadata["config_hash"] == summary["config_hash"]
    assert metadata["mode"] == "train"
    assert metadata["packages"]["torch"]
    assert "real_env_steps" in metadata


def test_eval_mode_loads_and_does_not_update(tmp_path: Path) -> None:
    """--eval uses a checkpoint, runs without updates, and leaves it untouched."""
    from chopstick_rl.training.train import main

    config = yaml.safe_load((ROOT / "python" / "configs" / "ppo.yaml").read_text(encoding="utf-8"))
    config["algorithm"]["max_steps"] = 3
    config["algorithm"]["minibatch_size"] = 2
    config_path = tmp_path / "ppo_short.yaml"
    config_path.write_text(yaml.safe_dump(config), encoding="utf-8")
    output = tmp_path / "run"
    common = [
        "--algorithm",
        "ppo",
        "--config",
        str(config_path),
        "--episodes",
        "1",
        "--max-steps",
        "3",
        "--use-mock",
        "--output-dir",
        str(output),
    ]
    assert main(common) == 0
    checkpoint = output / "checkpoints" / "latest.pt"
    before = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    train_summary = json.loads((output / "summary.json").read_text(encoding="utf-8"))
    assert main([*common, "--eval"]) == 0
    after = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    eval_summary = json.loads((output / "summary.json").read_text(encoding="utf-8"))
    assert after == before
    assert eval_summary["mode"] == "eval"
    assert eval_summary["deterministic"] is True
    assert eval_summary["checkpoint_total_steps"] == train_summary["agent_total_steps"]
    assert eval_summary["real_env_steps"] > 0


@pytest.mark.parametrize(
    "algorithm", ["dqn", "reinforce", "grpo", "trpo", "ppo", "pets", "alphazero"]
)
def test_every_algorithm_runs_through_the_trainer_cli(
    algorithm: str, tmp_path: Path
) -> None:
    """Every shipped YAML config works through the common CLI in mock mode."""
    from chopstick_rl.training.train import main

    output = tmp_path / algorithm
    assert main(
        [
            "--algorithm",
            algorithm,
            "--config",
            str(ROOT / "python" / "configs" / f"{algorithm}.yaml"),
            "--episodes",
            "1",
            "--max-steps",
            "1",
            "--use-mock",
            "--output-dir",
            str(output),
        ]
    ) == 0
    summary = json.loads((output / "summary.json").read_text(encoding="utf-8"))
    assert summary["algorithm"] == algorithm
    assert summary["real_env_steps"] > 0
    assert (output / "checkpoints" / "latest.pt").is_file()


def test_comparison_cli_writes_summaries_and_four_plots(tmp_path: Path) -> None:
    """The comparison CLI aggregates runs, optionally adds PID, and plots."""
    data = sample_episodes()
    run_a = tmp_path / "runs" / "a"
    run_b = tmp_path / "runs" / "b"
    run_a.mkdir(parents=True)
    run_b.mkdir(parents=True)
    data[data["algorithm"] == "ppo"].to_csv(run_a / "episodes.csv", index=False)
    data[data["algorithm"] == "dqn"].to_csv(run_b / "episodes.csv", index=False)
    output = tmp_path / "comparison"
    assert compare_main(
        [
            "--runs",
            str(run_a),
            str(run_b),
            "--output-dir",
            str(output),
            "--include-pid",
            "--pid-use-mock",
            "--pid-episodes",
            "1",
            "--pid-max-steps",
            "3",
        ]
    ) == 0
    for name in (
        "comparison_episodes.csv",
        "comparison_summary.csv",
        "comparison_summary.json",
        "reward_vs_steps.png",
        "success_vs_steps.png",
        "catch_accuracy.png",
        "algorithm_summary.png",
    ):
        assert (output / name).is_file(), name
    report = json.loads((output / "comparison_summary.json").read_text(encoding="utf-8"))
    algorithms = {row["algorithm"] for row in report["summary"]}
    assert algorithms == {"dqn", "ppo", "pid"}
    assert report["aggregation"] == "seed_level"
    assert report["ci_method"] == "student_t_95"


def test_comparison_cli_aggregates_heldout_eval_runs_at_seed_level(tmp_path: Path) -> None:
    """Held-out eval runs sharing identical eval seeds are aggregated per run first."""
    run_dirs: list[str] = []
    # Three trained PPO seeds evaluated on identical held-out seeds 100000..100002,
    # with unequal episode counts on seed 1 to verify equal per-seed weighting.
    eval_specs = [
        ("ppo_seed1000_eval", [100000], [0.0], [0.0]),
        ("ppo_seed2000_eval", [100000, 100001, 100002], [10.0, 10.0, 10.0], [1.0, 1.0, 1.0]),
        ("ppo_seed3000_eval", [100000, 100001, 100002], [20.0, 20.0, 20.0], [1.0, 1.0, 1.0]),
    ]
    for name, eval_seeds, rewards, catches in eval_specs:
        run_dir = tmp_path / name
        run_dir.mkdir(parents=True)
        pd.DataFrame(
            [
                {
                    "episode": idx,
                    "algorithm": "ppo",
                    "seed": eval_seed,
                    "deterministic": True,
                    "episode_reward": reward,
                    "catch_success": success,
                    "steps": 5,
                    "position_error": 1.0,
                    "relative_velocity": 1.0,
                }
                for idx, (eval_seed, reward, success) in enumerate(
                    zip(eval_seeds, rewards, catches, strict=True)
                )
            ]
        ).to_csv(run_dir / "episodes.csv", index=False)
        run_dirs.append(str(run_dir))

    output = tmp_path / "comparison_heldout"
    assert (
        compare_main(
            [
                "--runs",
                *run_dirs,
                "--output-dir",
                str(output),
                "--include-pid",
                "--pid-use-mock",
                "--pid-seed",
                "100000",
                "--pid-episodes",
                "3",
                "--pid-max-steps",
                "3",
            ]
        )
        == 0
    )
    report = json.loads((output / "comparison_summary.json").read_text(encoding="utf-8"))
    by_algo = {row["algorithm"]: row for row in report["summary"]}
    assert by_algo["ppo"]["seeds"] == 3
    assert by_algo["ppo"]["episodes"] == 7
    assert by_algo["ppo"]["mean_reward"] == pytest.approx(10.0)
    assert by_algo["ppo"]["min_reward"] == pytest.approx(0.0)
    assert by_algo["ppo"]["max_reward"] == pytest.approx(20.0)
    assert by_algo["ppo"]["ci95_reward"] is not None
    assert by_algo["pid"]["seeds"] == 1
    assert by_algo["pid"]["episodes"] == 3
    assert by_algo["pid"]["ci95_reward"] is None
    assert report["curve_band"] == "std"


def test_learning_curves_aggregate_across_seeds_with_shaded_bands(tmp_path: Path) -> None:
    """Learning curves reset step cumsum per seed and draw across-seed uncertainty bands."""
    import matplotlib.pyplot as plt
    from matplotlib.collections import PolyCollection

    rows = []
    for base_seed, offset in ((1000, 0.0), (2000, 10.0), (3000, 20.0)):
        for ep in range(3):
            rows.append(
                {
                    "algorithm": "ppo",
                    "base_seed": base_seed,
                    "seed": base_seed + ep,
                    "episode": ep,
                    "episode_reward": offset + float(ep),
                    "catch_success": float(ep >= 1 or base_seed == 3000),
                    "steps": 10,
                }
            )
    episodes = pd.DataFrame(rows)

    per_seed_success = success_by_step(episodes, window=2)
    # Cumulative steps reset within each seed (max 30, not 90 across 3 seeds).
    assert per_seed_success["cumulative_steps"].max() == 30

    curves = learning_curve_stats(episodes, value_col="episode_reward")
    assert curves["real_env_steps"].tolist() == [10.0, 20.0, 30.0]
    assert curves["seeds"].tolist() == [3, 3, 3]
    assert curves["mean"].tolist() == pytest.approx([10.0, 11.0, 12.0])
    assert curves["min"].tolist() == pytest.approx([0.0, 1.0, 2.0])
    assert curves["max"].tolist() == pytest.approx([20.0, 21.0, 22.0])
    assert curves["std"].tolist() == pytest.approx([10.0, 10.0, 10.0])

    fig, axis = plt.subplots()
    try:
        _plot_seeded_curve(axis, curves, band="std")
        poly_bands = [child for child in axis.collections if isinstance(child, PolyCollection)]
        assert len(poly_bands) == 1
        labels = [line.get_label() for line in axis.get_lines()]
        assert labels == ["ppo (mean ± 1 std, n=3)"]
    finally:
        plt.close(fig)

    reward_png = plot_reward_curves(episodes, tmp_path)
    success_png = plot_success_rates(episodes, tmp_path, window=2)
    assert reward_png.is_file() and reward_png.stat().st_size > 1000
    assert success_png.is_file() and success_png.stat().st_size > 1000


def test_learning_curves_do_not_extrapolate_shorter_or_later_seeds(tmp_path: Path) -> None:
    """Seeds contribute to curve stats only within their observed step range."""
    import matplotlib.pyplot as plt
    from matplotlib.collections import PolyCollection

    rows = [
        # Seed 1000 spans [10, 20]
        {"algorithm": "ppo", "base_seed": 1000, "seed": 1000, "episode": 0, "episode_reward": 0.0, "catch_success": 0.0, "steps": 10},
        {"algorithm": "ppo", "base_seed": 1000, "seed": 1001, "episode": 1, "episode_reward": 10.0, "catch_success": 1.0, "steps": 10},
        # Seed 2000 starts at 20 and runs to 40 (nothing observed at step 10)
        {"algorithm": "ppo", "base_seed": 2000, "seed": 2000, "episode": 0, "episode_reward": 30.0, "catch_success": 1.0, "steps": 20},
        {"algorithm": "ppo", "base_seed": 2000, "seed": 2001, "episode": 1, "episode_reward": 50.0, "catch_success": 1.0, "steps": 20},
    ]
    curves = learning_curve_stats(pd.DataFrame(rows), value_col="episode_reward").set_index(
        "real_env_steps"
    )

    assert curves.index.tolist() == [10.0, 20.0, 40.0]
    # Step 10: only seed 1000 exists (no backward clamp from seed 2000).
    assert curves.loc[10.0, "seeds"] == 1
    assert curves.loc[10.0, "mean"] == pytest.approx(0.0)
    assert pd.isna(curves.loc[10.0, "std"])
    # Step 20: both seed 1000 (10.0) and seed 2000 (30.0) overlap.
    assert curves.loc[20.0, "seeds"] == 2
    assert curves.loc[20.0, "mean"] == pytest.approx(20.0)
    # Step 40: only seed 2000 continues (no forward clamp from seed 1000's final 10.0).
    assert curves.loc[40.0, "seeds"] == 1
    assert curves.loc[40.0, "mean"] == pytest.approx(50.0)
    assert pd.isna(curves.loc[40.0, "std"])

    # Plot works cleanly even when only one interior step has >= 2 active seeds.
    fig, axis = plt.subplots()
    try:
        _plot_seeded_curve(axis, curves.reset_index(), band="std")
        labels = [line.get_label() for line in axis.get_lines()]
        assert labels == ["ppo (mean ± 1 std, n=2)"]
        assert [c for c in axis.collections if isinstance(c, PolyCollection)] == []
    finally:
        plt.close(fig)

    reward_png = plot_reward_curves(pd.DataFrame(rows), tmp_path)
    assert reward_png.is_file() and reward_png.stat().st_size > 1000
