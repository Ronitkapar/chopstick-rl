"""Matplotlib comparison figures generated from experiment CSVs."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from chopstick_rl.evaluation.metrics import learning_curve_stats, success_by_step

_BAND_LABELS: dict[str, str] = {
    "std": "mean ± 1 std",
    "ci95": "mean ± 95% CI",
    "minmax": "mean, min–max",
}


def _save(figure: plt.Figure, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)
    return path


def _plot_seeded_curve(
    axis: plt.Axes,
    curves: pd.DataFrame,
    *,
    band: str = "std",
    clip_bounds: tuple[float, float] | None = None,
) -> None:
    if band not in _BAND_LABELS:
        raise ValueError(f"band must be one of {sorted(_BAND_LABELS)}")
    if curves.empty:
        return

    for algorithm, group in curves.groupby("algorithm", sort=True):
        steps = group["real_env_steps"].to_numpy(dtype=float)
        mean = group["mean"].to_numpy(dtype=float)
        seed_counts = group["seeds"].to_numpy(dtype=int)
        max_seeds = int(seed_counts.max())
        if max_seeds >= 2:
            label = f"{algorithm} ({_BAND_LABELS[band]}, n={max_seeds})"
        else:
            label = f"{algorithm} (n=1)"
        (line,) = axis.plot(steps, mean, label=label, alpha=0.9)

        has_band = seed_counts >= 2
        if int(has_band.sum()) >= 2:
            if band == "minmax":
                low = group["min"].to_numpy(dtype=float)
                high = group["max"].to_numpy(dtype=float)
            else:
                half = np.nan_to_num(group[band].to_numpy(dtype=float), nan=0.0)
                low = mean - half
                high = mean + half
            if clip_bounds is not None:
                low = np.clip(low, clip_bounds[0], clip_bounds[1])
                high = np.clip(high, clip_bounds[0], clip_bounds[1])
            axis.fill_between(
                steps,
                low,
                high,
                where=has_band,
                interpolate=False,
                color=line.get_color(),
                alpha=0.2,
            )


def plot_reward_curves(
    episodes: pd.DataFrame,
    output: str | Path,
    *,
    band: str = "std",
) -> Path:
    """Across-seed mean episode reward versus real environment steps with uncertainty band."""
    figure, axis = plt.subplots(figsize=(9, 5))
    curves = learning_curve_stats(episodes, value_col="episode_reward")
    _plot_seeded_curve(axis, curves, band=band)
    axis.set_xlabel("Real environment steps")
    axis.set_ylabel("Episode reward")
    axis.set_title("Reward vs. real environment steps")
    axis.grid(alpha=0.3)
    if not curves.empty:
        axis.legend()
    return _save(figure, Path(output) / "reward_vs_steps.png")


def plot_success_rates(
    episodes: pd.DataFrame,
    output: str | Path,
    window: int = 10,
    *,
    band: str = "std",
) -> Path:
    """Across-seed rolling catch success rate versus real steps with uncertainty band."""
    figure, axis = plt.subplots(figsize=(9, 5))
    per_seed = success_by_step(episodes, window=window)
    curves = learning_curve_stats(per_seed, value_col="rolling_success")
    _plot_seeded_curve(axis, curves, band=band, clip_bounds=(0.0, 1.0))
    axis.set_xlabel("Real environment steps")
    axis.set_ylabel(f"Success rate ({window}-episode rolling)")
    axis.set_title("Catch success rate")
    axis.set_ylim(-0.05, 1.05)
    axis.grid(alpha=0.3)
    if not curves.empty:
        axis.legend()
    return _save(figure, Path(output) / "success_vs_steps.png")


def plot_catch_accuracy(episodes: pd.DataFrame, output: str | Path) -> Path:
    """Position error and relative velocity at termination by algorithm."""
    figure, (axis_a, axis_b) = plt.subplots(1, 2, figsize=(11, 4))
    if not episodes.empty and "position_error" in episodes.columns:
        episodes.boxplot(column="position_error", by="algorithm", ax=axis_a)
    else:
        axis_a.text(0.5, 0.5, "no position_error column", ha="center", va="center")
    if not episodes.empty and "relative_velocity" in episodes.columns:
        episodes.boxplot(column="relative_velocity", by="algorithm", ax=axis_b)
    else:
        axis_b.text(0.5, 0.5, "no relative_velocity column", ha="center", va="center")
    axis_a.set_title("Position error")
    axis_b.set_title("Relative velocity")
    axis_a.set_xlabel("")
    axis_b.set_xlabel("")
    figure.suptitle("")
    return _save(figure, Path(output) / "catch_accuracy.png")


def plot_summary(summary: pd.DataFrame, output: str | Path) -> Path:
    """Mean reward and success rate with variability across seeds."""
    figure, (axis_a, axis_b) = plt.subplots(1, 2, figsize=(11, 4))
    if not summary.empty:
        algorithms = summary["algorithm"]
        reward_err = (
            summary["std_reward"].fillna(0) if "std_reward" in summary.columns else None
        )
        success_err = (
            summary["std_success_rate"].fillna(0)
            if "std_success_rate" in summary.columns
            else None
        )
        axis_a.bar(algorithms, summary["mean_reward"], yerr=reward_err)
        axis_b.bar(algorithms, summary["success_rate"], yerr=success_err)
    axis_a.set_ylabel("Mean episode reward")
    axis_b.set_ylabel("Success rate")
    axis_a.tick_params(axis="x", rotation=45)
    axis_b.tick_params(axis="x", rotation=45)
    axis_a.grid(alpha=0.3, axis="y")
    axis_b.grid(alpha=0.3, axis="y")
    return _save(figure, Path(output) / "algorithm_summary.png")
