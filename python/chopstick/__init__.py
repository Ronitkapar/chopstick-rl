"""CHOPSTICK: a Gymnasium-style environment for rocket-catching research.

Examples
--------
>>> import chopstick
>>> env = chopstick.make("SuperHeavyCatch-v0", use_unity=False)
>>> observation, info = env.reset(seed=42)
>>> observation, reward, terminated, truncated, info = env.step(
...     env.action_space.sample()
... )
>>> observation.shape
(36,)
>>> env.close()

Importing this package registers ``SuperHeavyCatch-v0`` with Gymnasium, so
``gymnasium.make`` also works.  The implementation remains in
:mod:`chopstick_rl`; this facade is the stable public entry point.
"""

from __future__ import annotations

from chopstick_rl import __version__
from chopstick_rl.environment import ChopstickEnv, EnvironmentProtocolError
from chopstick_rl.environment.registration import ENV_ID, register_environments

from chopstick.make import make

register_environments()

__all__ = [
    "ENV_ID",
    "ChopstickEnv",
    "EnvironmentProtocolError",
    "__version__",
    "make",
    "register_environments",
]
