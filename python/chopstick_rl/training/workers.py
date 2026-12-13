"""Plan and run independent CHOPSTICK workers without port or seed collisions.

A worker is one Python process talking to one Unity instance (or one mock
bridge).  Every worker needs its own UDP port, seed and output directory.  This
module keeps that assignment in one place so a multi-worker experiment cannot
silently reuse a socket or a seed.

The CLI prints a validated worker plan:

    python -m chopstick_rl.training.workers --workers 4 --base-port 55001

Use :class:`WorkerPool` when a caller wants the corresponding environments:

    from chopstick_rl.training.workers import WorkerPool, assign_workers

    specs = assign_workers(2, base_port=55001, base_seed=10)
    with WorkerPool(specs, use_mock=True) as pool:
        for env, spec in zip(pool.envs, specs):
            env.reset(seed=spec.seed)
"""

from __future__ import annotations

import argparse
import copy
import json
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Self

from chopstick_rl.environment.chopstick_env import ChopstickEnv
from chopstick_rl.environment.mock_unity import MockUnityBridge
from chopstick_rl.environment.unity_bridge import BridgeConfig, UnityBridge

DEFAULT_HOST = "127.0.0.1"
DEFAULT_BASE_PORT = 55001
DEFAULT_BASE_SEED = 42
DEFAULT_OUTPUT_ROOT = Path("experiments/results")


@dataclass(frozen=True)
class WorkerSpec:
    """Everything one worker needs to run independently.

    ``output_dir`` is intentionally part of the spec: two workers writing to
    the same directory would overwrite each other's ``episodes.csv`` and
    checkpoints even when their ports and seeds differ.
    """

    worker_id: int
    host: str
    port: int
    seed: int
    output_dir: Path

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-friendly representation for plans and logs."""
        return {
            "worker_id": int(self.worker_id),
            "host": self.host,
            "port": int(self.port),
            "seed": int(self.seed),
            "output_dir": str(self.output_dir),
        }


def validate_worker_specs(specs: Sequence[WorkerSpec]) -> None:
    """Reject assignments that would make workers interfere with each other.

    Duplicate ``(host, port)`` pairs are invalid because two clients cannot
    own the same Unity endpoint.  Duplicate seeds are invalid because they
    would make the claimed independent runs correlated.  Duplicate output
    directories are invalid because artifacts would overwrite each other.
    """
    if not specs:
        raise ValueError("at least one worker is required")

    worker_ids: set[int] = set()
    endpoints: set[tuple[str, int]] = set()
    seeds: set[int] = set()
    output_dirs: set[str] = set()

    for spec in specs:
        if not isinstance(spec, WorkerSpec):
            raise TypeError(f"expected WorkerSpec, got {type(spec).__name__}")
        if spec.worker_id < 0:
            raise ValueError(f"worker_id must be non-negative, got {spec.worker_id}")
        if spec.worker_id in worker_ids:
            raise ValueError(f"duplicate worker_id: {spec.worker_id}")
        worker_ids.add(spec.worker_id)

        host = spec.host.strip()
        if not host:
            raise ValueError(f"worker {spec.worker_id} has an empty host")
        if not 1 <= spec.port <= 65535:
            raise ValueError(
                f"worker {spec.worker_id} has invalid UDP port {spec.port}; "
                "expected 1..65535"
            )
        endpoint = (host.lower(), spec.port)
        if endpoint in endpoints:
            raise ValueError(
                f"duplicate host/port assignment for worker {spec.worker_id}: "
                f"{host}:{spec.port}"
            )
        endpoints.add(endpoint)

        if spec.seed < 0:
            raise ValueError(
                f"worker {spec.worker_id} has negative seed {spec.seed}; "
                "use a non-negative seed"
            )
        if spec.seed in seeds:
            raise ValueError(
                f"duplicate seed assignment for worker {spec.worker_id}: {spec.seed}"
            )
        seeds.add(spec.seed)

        output = str(Path(spec.output_dir))
        if output in output_dirs:
            raise ValueError(
                f"duplicate output directory for worker {spec.worker_id}: {output}"
            )
        output_dirs.add(output)


def assign_workers(
    count: int,
    *,
    host: str = DEFAULT_HOST,
    base_port: int = DEFAULT_BASE_PORT,
    base_seed: int = DEFAULT_BASE_SEED,
    output_root: str | Path = DEFAULT_OUTPUT_ROOT,
) -> list[WorkerSpec]:
    """Return ``count`` non-overlapping worker assignments.

    Ports are consecutive and seeds are ``base_seed + worker_id``.  A typical
    four-worker run uses ports 55001-55004 and seeds 42-45.
    """
    if count < 1:
        raise ValueError(f"worker count must be positive, got {count}")
    if not host.strip():
        raise ValueError("host must not be empty")
    if not 1 <= base_port <= 65535:
        raise ValueError(f"base_port must be in 1..65535, got {base_port}")
    if base_port + count - 1 > 65535:
        raise ValueError(
            f"worker ports would exceed 65535: base_port={base_port}, count={count}"
        )
    if base_seed < 0:
        raise ValueError(f"base_seed must be non-negative, got {base_seed}")

    root = Path(output_root)
    specs = [
        WorkerSpec(
            worker_id=index,
            host=host.strip(),
            port=base_port + index,
            seed=base_seed + index,
            output_dir=root / f"worker_{index:02d}_seed_{base_seed + index}",
        )
        for index in range(count)
    ]
    validate_worker_specs(specs)
    return specs


def make_worker_env(
    spec: WorkerSpec,
    *,
    config: dict[str, Any] | None = None,
    use_mock: bool = False,
    bridge: Any | None = None,
    render_mode: str | None = None,
) -> ChopstickEnv:
    """Create the environment for one worker.

    ``use_mock=True`` creates an in-process bridge for tests and smoke runs.
    Otherwise the returned environment owns a UDP client pointed at
    ``spec.host:spec.port``.  Passing ``bridge`` is useful for tests or custom
    transports and bypasses both creation paths.
    """
    if bridge is None:
        if use_mock:
            bridge = MockUnityBridge(seed=spec.seed)
        else:
            bridge = UnityBridge(
                BridgeConfig(host=spec.host, port=spec.port)
            )

    worker_config = copy.deepcopy(config or {})
    environment = worker_config.setdefault("environment", {})
    environment["unity_host"] = spec.host
    environment["unity_port"] = int(spec.port)
    return ChopstickEnv(
        config=worker_config,
        use_unity=not use_mock,
        bridge=bridge,
        render_mode=render_mode,
    )


class WorkerPool:
    """Own a set of worker environments and close them together.

    The pool does not spawn processes or Unity instances; it creates the client
    side of each worker.  Use one pool per machine/experiment, with specs from
    :func:`assign_workers`.
    """

    def __init__(
        self,
        specs: Sequence[WorkerSpec],
        *,
        config: dict[str, Any] | None = None,
        use_mock: bool = False,
        render_mode: str | None = None,
    ) -> None:
        validate_worker_specs(specs)
        self.specs = tuple(specs)
        self.config = config
        self.use_mock = use_mock
        self.render_mode = render_mode
        self._envs: list[ChopstickEnv] | None = None

    def start(self) -> Self:
        """Create every environment, closing earlier ones if a later one fails."""
        if self._envs is not None:
            raise RuntimeError("WorkerPool is already started")
        envs: list[ChopstickEnv] = []
        try:
            for spec in self.specs:
                envs.append(
                    make_worker_env(
                        spec,
                        config=self.config,
                        use_mock=self.use_mock,
                        render_mode=self.render_mode,
                    )
                )
        except Exception:
            for env in envs:
                env.close()
            raise
        self._envs = envs
        return self

    @property
    def envs(self) -> tuple[ChopstickEnv, ...]:
        """Return the live environments after :meth:`start`."""
        if self._envs is None:
            raise RuntimeError("WorkerPool has not been started")
        return tuple(self._envs)

    def close(self) -> None:
        """Close every environment and make the pool reusable."""
        if self._envs is None:
            return
        for env in self._envs:
            env.close()
        self._envs = None

    def __enter__(self) -> Self:
        return self.start()

    def __exit__(self, *args: object) -> None:
        self.close()


def build_parser() -> argparse.ArgumentParser:
    """Define the worker-plan CLI."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=2, help="number of workers")
    parser.add_argument("--host", default=DEFAULT_HOST, help="Unity host")
    parser.add_argument(
        "--base-port", type=int, default=DEFAULT_BASE_PORT, help="first UDP port"
    )
    parser.add_argument(
        "--base-seed", type=int, default=DEFAULT_BASE_SEED, help="first seed"
    )
    parser.add_argument(
        "--output-root",
        default=str(DEFAULT_OUTPUT_ROOT),
        help="parent directory for per-worker run artifacts",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="emit the plan as JSON instead of a table",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """Validate and print a worker plan."""
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        specs = assign_workers(
            args.workers,
            host=args.host,
            base_port=args.base_port,
            base_seed=args.base_seed,
            output_root=args.output_root,
        )
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    if args.json:
        print(json.dumps([spec.to_dict() for spec in specs], indent=2))
        return 0

    print(f"{'worker':>6}  {'host':<15}  {'port':>5}  {'seed':>6}  output")
    for spec in specs:
        print(
            f"{spec.worker_id:>6}  {spec.host:<15}  {spec.port:>5}  "
            f"{spec.seed:>6}  {spec.output_dir}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
