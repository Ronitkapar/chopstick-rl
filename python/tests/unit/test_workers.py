"""Tests for collision-free multi-worker orchestration."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from chopstick_rl.environment.mock_unity import MockUnityBridge, MockUnityServer, free_port
from chopstick_rl.training.workers import (
    WorkerPool,
    WorkerSpec,
    assign_workers,
    build_parser,
    main,
    make_worker_env,
    validate_worker_specs,
)


def _free_ports(count: int) -> list[int]:
    """Return distinct free UDP ports for the test servers."""
    ports: list[int] = []
    while len(ports) < count:
        candidate = free_port()
        if candidate not in ports:
            ports.append(candidate)
    return ports


def test_assign_workers_produces_contiguous_non_overlapping_specs(tmp_path: Path) -> None:
    """Ports, seeds and output directories are assigned deterministically."""
    specs = assign_workers(3, base_port=56001, base_seed=10, output_root=tmp_path)

    assert [spec.worker_id for spec in specs] == [0, 1, 2]
    assert [spec.port for spec in specs] == [56001, 56002, 56003]
    assert [spec.seed for spec in specs] == [10, 11, 12]
    assert [spec.output_dir for spec in specs] == [
        tmp_path / "worker_00_seed_10",
        tmp_path / "worker_01_seed_11",
        tmp_path / "worker_02_seed_12",
    ]
    validate_worker_specs(specs)


def test_duplicate_port_is_rejected(tmp_path: Path) -> None:
    """Two clients cannot own the same host/port pair."""
    specs = [
        WorkerSpec(0, "127.0.0.1", 56001, 1, tmp_path / "a"),
        WorkerSpec(1, "127.0.0.1", 56001, 2, tmp_path / "b"),
    ]
    with pytest.raises(ValueError, match="duplicate host/port"):
        validate_worker_specs(specs)


def test_duplicate_seed_is_rejected(tmp_path: Path) -> None:
    """Independent workers must not silently reuse a seed."""
    specs = [
        WorkerSpec(0, "127.0.0.1", 56001, 7, tmp_path / "a"),
        WorkerSpec(1, "127.0.0.1", 56002, 7, tmp_path / "b"),
    ]
    with pytest.raises(ValueError, match="duplicate seed"):
        validate_worker_specs(specs)


def test_duplicate_output_directory_is_rejected(tmp_path: Path) -> None:
    """Workers must not overwrite each other's run artifacts."""
    specs = [
        WorkerSpec(0, "127.0.0.1", 56001, 1, tmp_path / "same"),
        WorkerSpec(1, "127.0.0.1", 56002, 2, tmp_path / "same"),
    ]
    with pytest.raises(ValueError, match="duplicate output directory"):
        validate_worker_specs(specs)


@pytest.mark.parametrize(
    ("count", "base_port", "base_seed"),
    [(0, 56001, 0), (2, 65535, 0), (1, 0, 0), (1, 56001, -1)],
)
def test_assign_workers_rejects_invalid_ranges(
    count: int, base_port: int, base_seed: int
) -> None:
    """Invalid counts, ports and seeds fail before any socket is opened."""
    with pytest.raises(ValueError):
        assign_workers(count, base_port=base_port, base_seed=base_seed)


def test_worker_pool_lifecycle(tmp_path: Path) -> None:
    """A pool creates each environment once and closes them together."""
    specs = assign_workers(2, base_port=56101, output_root=tmp_path)
    pool = WorkerPool(specs, use_mock=True)

    with pytest.raises(RuntimeError, match="not been started"):
        _ = pool.envs

    pool.start()
    try:
        assert len(pool.envs) == 2
        assert pool.envs[0] is not pool.envs[1]
        with pytest.raises(RuntimeError, match="already started"):
            pool.start()
    finally:
        pool.close()

    with pytest.raises(RuntimeError, match="not been started"):
        _ = pool.envs

    # A closed pool can be started again.
    with WorkerPool(specs, use_mock=True) as reused:
        assert len(reused.envs) == 2


def test_make_worker_env_uses_spec_connection_settings(tmp_path: Path) -> None:
    """The generated environment carries the worker host and port."""
    spec = WorkerSpec(0, "127.0.0.1", 56201, 99, tmp_path / "run")
    env = make_worker_env(spec, use_mock=True)
    try:
        assert env.config["environment"]["unity_host"] == "127.0.0.1"
        assert env.config["environment"]["unity_port"] == 56201
        observation, info = env.reset(seed=spec.seed)
        assert observation.shape == (36,)
        assert info["observation_version"] == 2
    finally:
        env.close()


def test_two_udp_workers_do_not_cross_talk(tmp_path: Path) -> None:
    """Separate ports and episode counters keep two live clients independent."""
    ports = _free_ports(2)
    servers = [
        MockUnityServer(ports[0], MockUnityBridge(seed=1, max_steps=20)),
        MockUnityServer(ports[1], MockUnityBridge(seed=2, max_steps=20)),
    ]
    for server in servers:
        server.start()

    specs = [
        WorkerSpec(0, "127.0.0.1", ports[0], 11, tmp_path / "w0"),
        WorkerSpec(1, "127.0.0.1", ports[1], 22, tmp_path / "w1"),
    ]
    try:
        with WorkerPool(specs) as pool:
            first, second = pool.envs
            first_reset, _ = first.reset(seed=11)
            first_again, _ = first.reset(seed=11)
            second_reset, _ = second.reset(seed=22)
            assert np.array_equal(first_reset, first_again)
            assert not np.array_equal(first_reset, second_reset)
            assert first.bridge.episode_id == 2
            assert second.bridge.episode_id == 1

            action = [0.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
            first.step(action)
            first.step(action)
            second.step(action)
            assert first.bridge.step_index == 2
            assert second.bridge.step_index == 1

            # Resetting one worker must not reset or renumber the other.
            first.reset(seed=12)
            assert first.bridge.episode_id == 3
            assert second.bridge.episode_id == 1
            assert second.bridge.step_index == 1
    finally:
        for server in servers:
            server.stop()


def test_cli_prints_json_plan(capsys: pytest.CaptureFixture[str]) -> None:
    """The CLI is a preflight tool: it validates and prints the assignment."""
    assert main(["--workers", "2", "--base-port", "56301", "--base-seed", "5", "--json"]) == 0
    plan = json.loads(capsys.readouterr().out)
    assert [row["port"] for row in plan] == [56301, 56302]
    assert [row["seed"] for row in plan] == [5, 6]
    assert plan[0]["output_dir"].endswith("worker_00_seed_5")


def test_cli_rejects_invalid_plan(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """The CLI returns a non-zero status for an impossible plan."""
    assert main(["--workers", "0"]) == 2
    captured = capsys.readouterr()
    assert "worker count must be positive" in captured.err


def test_parser_exposes_the_documented_flags() -> None:
    """The CLI surface stays small and documented."""
    parser = build_parser()
    args = parser.parse_args(
        ["--workers", "4", "--host", "10.0.0.5", "--base-port", "57001", "--base-seed", "3"]
    )
    assert (args.workers, args.host, args.base_port, args.base_seed) == (
        4,
        "10.0.0.5",
        57001,
        3,
    )
