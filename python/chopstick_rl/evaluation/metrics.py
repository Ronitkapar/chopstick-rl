"""Metrics and aggregation for cross-algorithm comparison."""

from __future__ import annotations

import math
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

# Exact two-tailed 95% Student-t critical values (t_{0.975, df}) for df = 1..30.
_T_CRIT_95: dict[int, float] = {
    1: 12.706205,
    2: 4.302653,
    3: 3.182446,
    4: 2.776445,
    5: 2.570582,
    6: 2.446912,
    7: 2.364624,
    8: 2.306004,
    9: 2.262157,
    10: 2.228139,
    11: 2.200985,
    12: 2.178813,
    13: 2.160369,
    14: 2.144787,
    15: 2.131450,
    16: 2.119905,
    17: 2.109816,
    18: 2.100922,
    19: 2.093024,
    20: 2.085963,
    21: 2.079614,
    22: 2.073873,
    23: 2.068658,
    24: 2.063899,
    25: 2.059539,
    26: 2.055529,
    27: 2.051831,
    28: 2.048407,
    29: 2.045230,
    30: 2.042272,
}


def _t_critical_95(df: int) -> float:
    """Return the two-tailed 95% Student-t critical value for ``df >= 1``."""
    if df <= 0:
        raise ValueError("degrees of freedom must be positive")
    if df in _T_CRIT_95:
        return _T_CRIT_95[df]
    # Cornish-Fisher expansion (accurate to < 2e-6 for df > 30).
    z = 1.959963984540054
    return (
        z
        + (z**3 + z) / (4.0 * df)
        + (5.0 * z**5 + 16.0 * z**3 + 3.0 * z) / (96.0 * df**2)
        + (3.0 * z**7 + 19.0 * z**5 + 17.0 * z**3 - 15.0 * z) / (384.0 * df**3)
    )


def _ci95_half_width(values: pd.Series) -> float:
    """Compute the 95% Student-t CI half-width across seed-level samples."""
    clean = values.dropna()
    count = len(clean)
    if count < 2:
        return float("nan")
    std = float(clean.std(ddof=1))
    return _t_critical_95(count - 1) * std / math.sqrt(count)


def _seed_group_key(episodes: pd.DataFrame) -> pd.Series:
    """Identify the independent run/seed unit for each episode row."""
    has_run = (
        episodes["run_id"].notna()
        if "run_id" in episodes.columns
        else pd.Series(False, index=episodes.index)
    )
    has_base = (
        episodes["base_seed"].notna()
        if "base_seed" in episodes.columns
        else pd.Series(False, index=episodes.index)
    )
    has_seed = (
        episodes["seed"].notna()
        if "seed" in episodes.columns
        else pd.Series(False, index=episodes.index)
    )

    keys: list[str] = []
    for idx in episodes.index:
        if has_run.loc[idx] and has_base.loc[idx]:
            keys.append(f"{episodes.at[idx, 'run_id']}::seed={episodes.at[idx, 'base_seed']}")
        elif has_run.loc[idx]:
            keys.append(str(episodes.at[idx, "run_id"]))
        elif has_base.loc[idx]:
            keys.append(str(episodes.at[idx, "base_seed"]))
        elif has_seed.loc[idx]:
            keys.append(str(episodes.at[idx, "seed"]))
        else:
            keys.append("default")
    return pd.Series(keys, index=episodes.index, dtype="object")


def load_episodes(paths: Sequence[str | Path]) -> pd.DataFrame:
    """Concatenate episode CSVs from run directories or CSV files."""
    frames: list[pd.DataFrame] = []
    for path in paths:
        source = Path(path)
        csv_path = source if source.is_file() else source / "episodes.csv"
        if not csv_path.is_file():
            raise FileNotFoundError(f"no episodes.csv in run: {source}")
        frame = pd.read_csv(csv_path)
        if "run_id" not in frame.columns:
            frame["run_id"] = str(csv_path.resolve())
        frames.append(frame)
    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, ignore_index=True)


def summarize(episodes: pd.DataFrame) -> pd.DataFrame:
    """Compute per-algorithm summary statistics aggregated at the seed/run level.

    Episodes are first averaged within each independent run/seed so every seed
    receives equal weight regardless of episode count. Dispersion (sample
    standard deviation, min-max range, and 95% Student-t CI half-width) is then
    computed across those seed-level summaries.
    """
    if episodes.empty:
        return pd.DataFrame()

    data = episodes.copy()
    data["catch_success"] = data["catch_success"].astype(float)
    data["_seed_unit"] = _seed_group_key(data)

    seed_agg: dict[str, tuple[str, str]] = {
        "episodes": ("episode", "count"),
        "mean_reward": ("episode_reward", "mean"),
        "success_rate": ("catch_success", "mean"),
        "mean_steps": ("steps", "mean"),
        "total_steps": ("steps", "sum"),
    }
    if "model_steps" in data.columns:
        seed_agg["total_model_steps"] = ("model_steps", "sum")
    if "search_steps" in data.columns:
        seed_agg["total_search_steps"] = ("search_steps", "sum")
    if "fuel_used" in data.columns:
        seed_agg["mean_fuel_used"] = ("fuel_used", "mean")
    if "position_error" in data.columns:
        seed_agg["mean_position_error"] = ("position_error", "mean")
    if "relative_velocity" in data.columns:
        seed_agg["mean_relative_velocity"] = ("relative_velocity", "mean")

    per_seed = data.groupby(["algorithm", "_seed_unit"], as_index=False).agg(**seed_agg)

    rows: list[dict[str, Any]] = []
    for algorithm, group in per_seed.groupby("algorithm", sort=True):
        row: dict[str, Any] = {
            "algorithm": algorithm,
            "episodes": int(group["episodes"].sum()),
            "seeds": len(group),
            "min_episodes_per_seed": int(group["episodes"].min()),
            "max_episodes_per_seed": int(group["episodes"].max()),
            "mean_reward": float(group["mean_reward"].mean()),
            "std_reward": float(group["mean_reward"].std(ddof=1)),
            "min_reward": float(group["mean_reward"].min()),
            "max_reward": float(group["mean_reward"].max()),
            "ci95_reward": _ci95_half_width(group["mean_reward"]),
            "success_rate": float(group["success_rate"].mean()),
            "std_success_rate": float(group["success_rate"].std(ddof=1)),
            "min_success_rate": float(group["success_rate"].min()),
            "max_success_rate": float(group["success_rate"].max()),
            "ci95_success_rate": _ci95_half_width(group["success_rate"]),
            "mean_steps": float(group["mean_steps"].mean()),
            "total_steps": int(group["total_steps"].sum()),
        }
        if "total_model_steps" in group.columns:
            row["total_model_steps"] = int(group["total_model_steps"].sum())
        if "total_search_steps" in group.columns:
            row["total_search_steps"] = int(group["total_search_steps"].sum())
        if "mean_fuel_used" in group.columns:
            row["mean_fuel_used"] = float(group["mean_fuel_used"].mean())
        if "mean_position_error" in group.columns:
            row["mean_position_error"] = float(group["mean_position_error"].mean())
        if "mean_relative_velocity" in group.columns:
            row["mean_relative_velocity"] = float(group["mean_relative_velocity"].mean())
        rows.append(row)

    return pd.DataFrame(rows)


def success_by_step(episodes: pd.DataFrame, window: int = 10) -> pd.DataFrame:
    """Rolling success rate per seed and algorithm ordered by cumulative steps."""
    if episodes.empty:
        return pd.DataFrame()
    data = episodes.copy()
    data["catch_success"] = data["catch_success"].astype(float)
    data["_seed_unit"] = _seed_group_key(data)
    if "episode" in data.columns:
        data = data.sort_values(["algorithm", "_seed_unit", "episode"], kind="mergesort")
    grouped = data.groupby(["algorithm", "_seed_unit"], sort=False)
    data["cumulative_steps"] = grouped["steps"].cumsum()
    data["rolling_success"] = grouped["catch_success"].transform(
        lambda values: values.rolling(window, min_periods=1).mean()
    )
    return data


def learning_curve_stats(
    episodes: pd.DataFrame,
    value_col: str = "episode_reward",
    max_points: int = 250,
) -> pd.DataFrame:
    """Aggregate per-seed curves onto a shared real-step grid per algorithm."""
    columns = ["algorithm", "real_env_steps", "seeds", "mean", "std", "min", "max", "ci95"]
    if episodes.empty:
        return pd.DataFrame(columns=columns)

    data = episodes.copy()
    if "_seed_unit" not in data.columns:
        data["_seed_unit"] = _seed_group_key(data)
    if "episode" in data.columns:
        data = data.sort_values(["algorithm", "_seed_unit", "episode"], kind="mergesort")
    if "cumulative_steps" not in data.columns:
        data["cumulative_steps"] = data.groupby(["algorithm", "_seed_unit"], sort=False)[
            "steps"
        ].cumsum()

    rows: list[dict[str, Any]] = []
    for algorithm, algo_group in data.groupby("algorithm", sort=True):
        seed_curves: list[tuple[np.ndarray, np.ndarray]] = []
        for _, seed_group in algo_group.groupby("_seed_unit", sort=True):
            collapsed = seed_group.groupby("cumulative_steps", as_index=False, sort=True)[
                value_col
            ].mean()
            xs = collapsed["cumulative_steps"].to_numpy(dtype=float)
            ys = collapsed[value_col].to_numpy(dtype=float)
            if len(xs) > 0:
                seed_curves.append((xs, ys))
        if not seed_curves:
            continue

        unique_steps = np.unique(np.concatenate([xs for xs, _ in seed_curves]))
        if len(unique_steps) <= max_points:
            grid = unique_steps
        else:
            single_steps = [xs for xs, _ in seed_curves if len(xs) == 1]
            grid_parts = [np.linspace(float(unique_steps[0]), float(unique_steps[-1]), max_points)]
            if single_steps:
                grid_parts.extend(single_steps)
            grid = np.unique(np.concatenate(grid_parts))

        # Do not extrapolate outside each seed's observed [min_step, max_step] range.
        sampled = np.vstack(
            [np.interp(grid, xs, ys, left=np.nan, right=np.nan) for xs, ys in seed_curves]
        )
        for col_idx, step_val in enumerate(grid):
            vals = pd.Series(sampled[:, col_idx], dtype=float).dropna()
            if vals.empty:
                continue
            active_seeds = len(vals)
            rows.append(
                {
                    "algorithm": algorithm,
                    "real_env_steps": float(step_val),
                    "seeds": active_seeds,
                    "mean": float(vals.mean()),
                    "std": float(vals.std(ddof=1)) if active_seeds >= 2 else float("nan"),
                    "min": float(vals.min()),
                    "max": float(vals.max()),
                    "ci95": _ci95_half_width(vals),
                }
            )
    return pd.DataFrame(rows, columns=columns)
